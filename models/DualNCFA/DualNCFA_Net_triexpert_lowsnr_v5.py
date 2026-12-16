# -*- coding: utf-8 -*-
"""
DualNCFA_Net_triexpert_lowsnr_v5.py

Low-SNR reliable tri-expert DualNCFA network for cross-channel modulation recognition.
Drop-in replacement for DualNCFA_Net.py used by baseline_dualncfa.py.

Key changes vs previous sync-QAM attempts:
  1) the handcrafted Sync-QAM expert is used as reliability-gated feature evidence,
     not as an aggressive hard logit calibrator;
  2) QAM evidence is extracted after RRC matched filtering and timing selection, but
     the model also receives timing-reliability/noise-reliability features so that
     low-SNR frames cannot dominate the final decision;
  3) bounded pair residuals are zero-initialized and gated by learned reliability;
  4) center_loss_fn is pair-aware for BPSK/QPSK/8PSK and 16QAM/64QAM.
"""

from __future__ import annotations

import math
from typing import Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from timm.models.layers import trunc_normal_
except Exception:  # pragma: no cover
    def trunc_normal_(tensor, std=0.02):
        with torch.no_grad():
            return tensor.normal_(0.0, std)

EPS = 1e-8


# =============================================================
# Basic complex/IQ modules
# =============================================================
class ComplexConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super().__init__()
        self.real_conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)
        self.imag_conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)

    def forward(self, x):
        I = x[:, 0:1, :]
        Q = x[:, 1:2, :]
        real = self.real_conv(I) - self.imag_conv(Q)
        imag = self.imag_conv(I) + self.real_conv(Q)
        return torch.cat([real, imag], dim=1)


class ComplexBatchNorm1d(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.bn_real = nn.BatchNorm1d(num_features, eps=eps, momentum=momentum)
        self.bn_imag = nn.BatchNorm1d(num_features, eps=eps, momentum=momentum)

    def forward(self, x):
        c = x.size(1) // 2
        return torch.cat([self.bn_real(x[:, :c, :]), self.bn_imag(x[:, c:, :])], dim=1)


def compute_differential(ap):
    diff1 = ap[:, :, 1:] - ap[:, :, :-1]
    diff2 = (ap[:, :, 2:] - ap[:, :, :-2]) * 0.5
    diff1 = F.pad(diff1, (0, 1), mode="replicate")
    diff2 = F.pad(diff2, (1, 1), mode="replicate")
    return torch.cat([diff1, diff2], dim=1)


class DDMNetGatedAPFusion(nn.Module):
    def __init__(self, out_ch=16):
        super().__init__()
        self.gate = nn.Sequential(nn.Conv1d(6, 6, 1, bias=False), nn.Sigmoid())
        self.proj = nn.Sequential(
            nn.Conv1d(6, out_ch, 1, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, S, D):
        sd = torch.cat([S, D], dim=1)
        gate = self.gate(sd)
        gs = gate[:, :2, :] * S
        gd = gate[:, 2:, :] * D
        return self.proj(torch.cat([gs, gd], dim=1))


class DepthwiseConv(nn.Module):
    def __init__(self, dim, kernel_size=3, dilation=1):
        super().__init__()
        pad = dilation * (kernel_size // 2)
        self.net = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size, padding=pad, dilation=dilation, groups=dim, bias=False),
            nn.BatchNorm1d(dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class MSTCPBlock(nn.Module):
    def __init__(self, dim, kernel_sizes=(3, 5, 7), dilations=(1, 2, 3)):
        super().__init__()
        branches = []
        for k, d in zip(kernel_sizes, dilations):
            branches.append(DepthwiseConv(dim, k, d))
        self.branches = nn.ModuleList(branches)
        self.proj = nn.Sequential(
            nn.Conv1d(dim * len(branches), dim, 1, bias=False),
            nn.BatchNorm1d(dim),
            nn.SiLU(inplace=True),
        )
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, x):
        y = self.proj(torch.cat([b(x) for b in self.branches], dim=1))
        return x + torch.tanh(self.alpha) * y


class NoiseRobustAttention(nn.Module):
    def __init__(self, dim, reduction=8):
        super().__init__()
        hidden = max(dim // reduction, 4)
        self.avg = nn.AdaptiveAvgPool1d(1)
        self.mx = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(dim * 2, hidden, bias=False),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, dim, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        s = torch.cat([self.avg(x).squeeze(-1), self.mx(x).squeeze(-1)], dim=1)
        g = self.fc(s).unsqueeze(-1)
        return x * g


class EnhancedMultiScaleBlock(nn.Module):
    def __init__(self, dim, mlp_ratio=2.0, downsample=False, drop=0.05):
        super().__init__()
        self.norm1 = nn.BatchNorm1d(dim)
        self.ms = nn.Sequential(
            DepthwiseConv(dim, 3, 1),
            DepthwiseConv(dim, 5, 2),
            nn.Conv1d(dim, dim, 1, bias=False),
            nn.BatchNorm1d(dim),
            nn.SiLU(inplace=True),
        )
        self.attn = NoiseRobustAttention(dim)
        hid = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.BatchNorm1d(dim),
            nn.Conv1d(dim, hid * 2, 1),
            nn.GLU(dim=1),
            nn.Dropout(drop),
            nn.Conv1d(hid, dim, 1),
        )
        self.drop = nn.Dropout(drop)
        self.down = nn.AvgPool1d(2) if downsample else nn.Identity()

    def forward(self, x):
        y = self.attn(self.ms(self.norm1(x)))
        x = x + self.drop(y)
        x = x + self.drop(self.ffn(x))
        return self.down(x)


class CrossModalGatedFusion(nn.Module):
    def __init__(self, in_dim_iq=16, in_dim_ap=16, out_dim=32, hidden_dim=32):
        super().__init__()
        in_dim = in_dim_iq + in_dim_ap
        self.base = nn.Sequential(
            nn.Conv1d(in_dim, hidden_dim, 1, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.gate = nn.Sequential(
            nn.Conv1d(in_dim, hidden_dim, 1, bias=True),
            nn.Sigmoid(),
        )
        self.out = nn.Sequential(
            nn.Conv1d(hidden_dim, out_dim, 1, bias=False),
            nn.BatchNorm1d(out_dim),
            nn.SiLU(inplace=True),
        )
        self.short = nn.Conv1d(in_dim, out_dim, 1, bias=False)

    def forward(self, f_iq, f_ap):
        z = torch.cat([f_iq, f_ap], dim=1)
        y = self.base(z) * self.gate(z)
        return self.out(y) + self.short(z)


# =============================================================
# Loss helpers expected by baseline_dualncfa.py
# =============================================================
class SupConLoss(nn.Module):
    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        features = F.normalize(features, dim=1)
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(features.device)
        logits = torch.div(torch.matmul(features, features.T), self.temperature)
        logits = logits - logits.max(dim=1, keepdim=True)[0].detach()
        logits_mask = torch.ones_like(mask) - torch.eye(mask.size(0), device=mask.device)
        mask = mask * logits_mask
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + EPS)
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask.sum(1) + EPS)
        return -mean_log_prob_pos.mean()


class PairAwareCenterLoss(nn.Module):
    def __init__(self, num_classes, feat_dim, pair_margin=0.45, pair_weight=0.35):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim) * 0.02)
        self.pairs = ((0, 1), (1, 2), (3, 4), (9, 10))
        self.pair_margin = pair_margin
        self.pair_weight = pair_weight

    def forward(self, features, labels):
        centers_batch = self.centers.index_select(0, labels)
        base = (features - centers_batch).pow(2).sum(dim=1).mean()
        pair_losses = []
        for a, b in self.pairs:
            mask = (labels == a) | (labels == b)
            if not bool(mask.any()):
                continue
            ca, cb = self.centers[a], self.centers[b]
            axis = F.normalize(cb - ca, dim=0)
            mid = 0.5 * (ca + cb)
            sign = torch.where(labels[mask] == b, 1.0, -1.0).to(features.device)
            score = ((features[mask] - mid) * axis).sum(dim=1) * sign
            pair_losses.append(F.relu(self.pair_margin - score).mean())
        if pair_losses:
            base = base + self.pair_weight * torch.stack(pair_losses).mean()
        return base


class ClassSeparationLoss(nn.Module):
    def __init__(self, margin=10.0):
        super().__init__()
        self.margin = margin

    def forward(self, centers):
        c = F.normalize(centers, dim=1)
        dist = torch.cdist(c, c).pow(2)
        n = centers.size(0)
        mask = 1.0 - torch.eye(n, device=centers.device)
        loss = F.relu(self.margin / max(n, 1) - dist) * mask
        return loss.sum() / (mask.sum() + EPS)


class FeatureDecoder(nn.Module):
    def __init__(self, dim, hidden=64, drop=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.SiLU(inplace=True),
            nn.Dropout(drop),
            nn.Linear(hidden, dim),
        )

    def forward(self, x):
        return self.net(x)


# =============================================================
# Synchronized QAM/PSK statistical expert
# =============================================================
def _rrc_taps(alpha=0.25, span_symbols=4, sps=2):
    n = span_symbols * sps
    t = torch.arange(-n / 2, n / 2 + 1, dtype=torch.float32) / float(sps)
    h = torch.zeros_like(t)
    for i, ti in enumerate(t):
        x = float(ti)
        if abs(x) < 1e-12:
            h[i] = 1.0 + alpha * (4.0 / math.pi - 1.0)
        elif alpha > 0 and abs(abs(x) - 1.0 / (4.0 * alpha)) < 1e-8:
            h[i] = alpha / math.sqrt(2.0) * (
                (1 + 2 / math.pi) * math.sin(math.pi / (4 * alpha))
                + (1 - 2 / math.pi) * math.cos(math.pi / (4 * alpha))
            )
        else:
            num = math.sin(math.pi * x * (1 - alpha)) + 4 * alpha * x * math.cos(math.pi * x * (1 + alpha))
            den = math.pi * x * (1 - (4 * alpha * x) ** 2)
            h[i] = num / (den + EPS)
    h = h / torch.sqrt((h * h).sum() + EPS)
    return h


def _qam_constellation(M: int):
    side = int(round(math.sqrt(M)))
    levels = torch.arange(-(side - 1), side, 2, dtype=torch.float32)
    ii, qq = torch.meshgrid(levels, levels, indexing="ij")
    cr = ii.reshape(-1)
    ci = qq.reshape(-1)
    p = torch.sqrt((cr.pow(2) + ci.pow(2)).mean() + EPS)
    return cr / p, ci / p


class SyncStatExpert(nn.Module):
    """Differentiable, batch-friendly expert features for 2x128 IQ frames."""

    def __init__(self):
        super().__init__()
        taps = _rrc_taps(alpha=0.25, span_symbols=4, sps=2).view(1, 1, -1)
        self.register_buffer("rrc", taps)
        c16r, c16i = _qam_constellation(16)
        c64r, c64i = _qam_constellation(64)
        self.register_buffer("c16r", c16r)
        self.register_buffer("c16i", c16i)
        self.register_buffer("c64r", c64r)
        self.register_buffer("c64i", c64i)
        self.register_buffer("ring16", torch.tensor([0.2, 1.0, 1.8], dtype=torch.float32))
        self.register_buffer("ring64", torch.tensor([2, 10, 18, 26, 34, 50, 58, 74, 98], dtype=torch.float32) / 42.0)
        self.register_buffer("axis16", torch.tensor([1, 3], dtype=torch.float32) / math.sqrt(10.0))
        self.register_buffer("axis64", torch.tensor([1, 3, 5, 7], dtype=torch.float32) / math.sqrt(42.0))
        # feature length returned by _extract_one plus 4 timing/reliability features
        self.out_dim = 75

    @staticmethod
    def _quantiles(x, qs=(0.10, 0.25, 0.50, 0.75, 0.90, 0.95)):
        xs, _ = torch.sort(x, dim=1)
        n = xs.size(1)
        outs = []
        for q in qs:
            idx = int(round(q * (n - 1)))
            outs.append(xs[:, idx])
        return outs

    @staticmethod
    def _entropy(p):
        p = p.clamp_min(EPS)
        return -(p * p.log()).sum(dim=1)

    def _soft_hist(self, x, centers, sigma):
        d = (x.unsqueeze(-1) - centers.view(1, 1, -1)).pow(2)
        w = F.softmax(-d / (2 * sigma * sigma), dim=-1)
        return w.mean(dim=1)

    def _min_dist_stats(self, xr, xi, cr, ci):
        dr = xr.unsqueeze(-1) - cr.view(1, 1, -1)
        di = xi.unsqueeze(-1) - ci.view(1, 1, -1)
        d2 = dr.pow(2) + di.pow(2)
        md = d2.min(dim=-1).values
        q = self._quantiles(md, (0.50, 0.75, 0.90))
        return [md.mean(dim=1), *q]

    def _phase_moments(self, xr, xi):
        phase = torch.atan2(xi, xr)
        outs = []
        for m in (2, 4, 8):
            outs.append(torch.cos(m * phase).mean(dim=1).abs())
            outs.append(torch.sin(m * phase).mean(dim=1).abs())
        if phase.size(1) > 1:
            dp = torch.atan2(torch.sin(phase[:, 1:] - phase[:, :-1]), torch.cos(phase[:, 1:] - phase[:, :-1]))
            for m in (2, 4, 8):
                outs.append(torch.cos(m * dp).mean(dim=1).abs())
        else:
            outs.extend([torch.zeros_like(outs[0]) for _ in range(3)])
        return outs

    def _extract_one(self, sym):
        xr = sym[:, 0, :]
        xi = sym[:, 1, :]
        xr = xr - xr.mean(dim=1, keepdim=True)
        xi = xi - xi.mean(dim=1, keepdim=True)
        p = (xr.pow(2) + xi.pow(2)).mean(dim=1, keepdim=True).clamp_min(EPS)
        xr = xr / torch.sqrt(p)
        xi = xi / torch.sqrt(p)
        r2 = xr.pow(2) + xi.pow(2)
        r = torch.sqrt(r2 + EPS)
        feats = []

        # radial robust statistics
        feats += [r2.mean(dim=1), r2.std(dim=1), r.mean(dim=1), r.std(dim=1)]
        feats += self._quantiles(r2)
        feats += [(r2 > t).float().mean(dim=1) for t in (0.55, 1.15, 1.75, 2.15)]

        # cumulant-like and high-order moments; useful but not decisive alone
        z2r = xr.pow(2) - xi.pow(2)
        z2i = 2.0 * xr * xi
        m20_abs = torch.sqrt(z2r.mean(dim=1).pow(2) + z2i.mean(dim=1).pow(2) + EPS)
        z4r = z2r.pow(2) - z2i.pow(2)
        z4i = 2.0 * z2r * z2i
        m40_abs = torch.sqrt(z4r.mean(dim=1).pow(2) + z4i.mean(dim=1).pow(2) + EPS)
        m42 = r2.pow(2).mean(dim=1) - m20_abs.pow(2) - 2.0
        feats += [m20_abs, m40_abs, m42.abs(), r.pow(6).mean(dim=1).log1p(), r.pow(8).mean(dim=1).log1p()]

        # axis absolute-level statistics: the most stable cue for 16QAM vs 64QAM
        axis = torch.cat([xr.abs(), xi.abs()], dim=1)
        feats += [axis.mean(dim=1), axis.std(dim=1)]
        feats += self._quantiles(axis)
        h16a = self._soft_hist(axis, self.axis16, sigma=0.10)
        h64a = self._soft_hist(axis, self.axis64, sigma=0.085)
        feats += [h16a[:, 0], h16a[:, 1], *[h64a[:, i] for i in range(4)]]
        ent16a = self._entropy(h16a) / math.log(2.0)
        ent64a = self._entropy(h64a) / math.log(4.0)
        eff64a = torch.exp(self._entropy(h64a)) / 4.0
        feats += [ent16a, ent64a, eff64a, (h64a[:, 2] + h64a[:, 3]), h64a[:, 3] - h64a[:, 0]]

        # ring-density statistics
        h16r = self._soft_hist(r2, self.ring16, sigma=0.13)
        h64r = self._soft_hist(r2, self.ring64, sigma=0.12)
        feats += [*[h16r[:, i] for i in range(3)], *[h64r[:, i] for i in range(9)]]
        feats += [self._entropy(h16r) / math.log(3.0), self._entropy(h64r) / math.log(9.0)]

        # nearest-template residual statistics, used as a weak cue only
        d16 = self._min_dist_stats(xr, xi, self.c16r, self.c16i)
        d64 = self._min_dist_stats(xr, xi, self.c64r, self.c64i)
        feats += d16 + d64
        feats += [d16[0] - d64[0], d16[-1] - d64[-1]]

        # phase / differential phase moments for PSK pairs
        feats += self._phase_moments(xr, xi)
        return torch.stack(feats, dim=1), m42.abs()

    def forward(self, iq):
        # matched filter both I/Q. Padding keeps length stable around 128.
        taps = self.rrc.to(dtype=iq.dtype, device=iq.device)
        pad = taps.size(-1) // 2
        i = F.conv1d(iq[:, 0:1, :], taps, padding=pad)
        q = F.conv1d(iq[:, 1:2, :], taps, padding=pad)
        mf = torch.cat([i, q], dim=1)
        # two possible timing phases for qamSps=2; trim to equal length.
        s0 = mf[:, :, 0::2]
        s1 = mf[:, :, 1::2]
        n = min(s0.size(-1), s1.size(-1))
        s0, s1 = s0[:, :, :n], s1[:, :, :n]
        f0, score0 = self._extract_one(s0)
        f1, score1 = self._extract_one(s1)
        choose1 = (score1 > score0).float().view(-1, 1)
        f_sel = f0 * (1.0 - choose1) + f1 * choose1
        # Reliability/timing features. High |C42| gap means timing is reliable;
        # low values warn the network not to over-trust constellation expert cues.
        ssum = score0 + score1 + EPS
        rel = (score0 - score1).abs() / ssum
        timing = torch.cat([
            score0.view(-1, 1), score1.view(-1, 1), rel.view(-1, 1), choose1
        ], dim=1)
        out = torch.cat([f_sel, timing], dim=1)
        return torch.nan_to_num(out, nan=0.0, posinf=5.0, neginf=-5.0)


class ExpertFusion(nn.Module):
    def __init__(self, raw_dim, feat_dim, hidden=96, drop=0.10):
        super().__init__()
        self.norm = nn.LayerNorm(raw_dim)
        self.mlp = nn.Sequential(
            nn.Linear(raw_dim, hidden),
            nn.SiLU(inplace=True),
            nn.Dropout(drop),
            nn.Linear(hidden, feat_dim),
            nn.SiLU(inplace=True),
        )
        self.reliability = nn.Sequential(
            nn.Linear(raw_dim, hidden // 2),
            nn.SiLU(inplace=True),
            nn.Linear(hidden // 2, 1),
            nn.Sigmoid(),
        )
        self.film = nn.Linear(feat_dim, feat_dim * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, raw, conv_feat):
        raw = torch.clamp(raw, -8.0, 8.0)
        z = self.norm(raw)
        e = self.mlp(z)
        rel = self.reliability(z)  # B,1
        gb = self.film(e)
        gamma, beta = gb.chunk(2, dim=1)
        gamma = 0.25 * torch.tanh(gamma) * rel
        beta = 0.25 * torch.tanh(beta) * rel
        fused = conv_feat * (1.0 + gamma) + beta
        return fused, e, rel


# =============================================================
# Main model
# =============================================================
class DualNCFA_Net(nn.Module):
    def __init__(
        self,
        num_classes=11,
        signal_length=128,
        feat_dim=64,
        num_blocks=5,
        drop_rate=0.20,
        lambda_c=0.004,
        lambda_s=0.001,
        proj_dim=32,
        ncfa_hidden=64,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.signal_length = signal_length
        stem_out = feat_dim // 4
        inner_dim = feat_dim // 2
        self.inner_dim = inner_dim

        self.complex_iq = nn.Sequential(
            ComplexConv1d(1, stem_out, kernel_size=5, padding=2),
            ComplexBatchNorm1d(stem_out),
            nn.SiLU(inplace=True),
        )
        self.iq_to_real = nn.Conv1d(stem_out * 2, stem_out, kernel_size=1)
        self.ms_tcp_iq = MSTCPBlock(stem_out, kernel_sizes=(3, 5, 9), dilations=(1, 2, 3))

        self.ap_fusion = DDMNetGatedAPFusion(out_ch=stem_out)
        self.ms_tcp_ap = MSTCPBlock(stem_out, kernel_sizes=(3, 5, 9), dilations=(1, 2, 3))

        self.fusion = CrossModalGatedFusion(stem_out, stem_out, out_dim=inner_dim, hidden_dim=inner_dim)
        blocks = []
        for i in range(num_blocks):
            blocks.append(EnhancedMultiScaleBlock(inner_dim, downsample=(i in [1, 3]), drop=0.05))
        self.blocks = nn.Sequential(*blocks)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.attn_pool = nn.Sequential(
            nn.Linear(inner_dim, inner_dim // 2), nn.SiLU(inplace=True), nn.Linear(inner_dim // 2, 1)
        )

        self.stat_expert = SyncStatExpert()
        self.expert_fusion = ExpertFusion(self.stat_expert.out_dim, inner_dim, hidden=96, drop=0.10)

        # Classifier: main head plus bounded, reliability-gated pair residuals.
        self.head_drop = nn.Dropout(drop_rate)
        self.head = nn.Linear(inner_dim, num_classes)
        pair_in = inner_dim * 2 + 1
        self.qam_pair_head = nn.Sequential(
            nn.Linear(pair_in, 48), nn.SiLU(inplace=True), nn.Dropout(0.10), nn.Linear(48, 2)
        )
        self.psk_pair_head = nn.Sequential(
            nn.Linear(pair_in, 48), nn.SiLU(inplace=True), nn.Dropout(0.10), nn.Linear(48, 3)
        )
        # zero-init pair residuals: no random early bias, no 16<->64 swing at epoch 0
        nn.init.zeros_(self.qam_pair_head[-1].weight)
        nn.init.zeros_(self.qam_pair_head[-1].bias)
        nn.init.zeros_(self.psk_pair_head[-1].weight)
        nn.init.zeros_(self.psk_pair_head[-1].bias)
        self.qam_residual_max = nn.Parameter(torch.tensor(0.18))
        self.psk_residual_max = nn.Parameter(torch.tensor(0.14))

        self.proj_head = nn.Sequential(
            nn.Linear(inner_dim, inner_dim),
            nn.SiLU(inplace=True),
            nn.Linear(inner_dim, proj_dim),
        )
        self.feat_decoder = FeatureDecoder(inner_dim, hidden=ncfa_hidden, drop=0.10)

        self.register_buffer("lambda_c_val", torch.tensor(lambda_c))
        self.register_buffer("lambda_s_val", torch.tensor(lambda_s))
        self.lambda_c = lambda_c
        self.lambda_s = lambda_s
        self.center_loss_fn = PairAwareCenterLoss(num_classes, inner_dim, pair_margin=0.45, pair_weight=0.40)
        self.sep_loss_fn = ClassSeparationLoss(margin=10.0)
        self._init_weights()
        # Re-apply zero init after global init
        nn.init.zeros_(self.qam_pair_head[-1].weight); nn.init.zeros_(self.qam_pair_head[-1].bias)
        nn.init.zeros_(self.psk_pair_head[-1].weight); nn.init.zeros_(self.psk_pair_head[-1].bias)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear)):
                trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm)):
                if getattr(m, "weight", None) is not None:
                    nn.init.ones_(m.weight)
                if getattr(m, "bias", None) is not None:
                    nn.init.zeros_(m.bias)

    @staticmethod
    def compute_ap(iq):
        I, Q = iq[:, 0, :], iq[:, 1, :]
        amp = torch.sqrt(I * I + Q * Q + EPS)
        phase = torch.atan2(Q, I)
        return torch.stack([amp, phase], dim=1)

    def augment_iq(self, iq):
        if not self.training:
            return iq
        B, _, L = iq.shape
        device, dtype = iq.device, iq.dtype
        x = iq
        # random phase rotation
        if torch.rand((), device=device) < 0.75:
            phi = (torch.rand(B, 1, 1, device=device, dtype=dtype) * 2.0 - 1.0) * math.pi
            c, s = torch.cos(phi), torch.sin(phi)
            I, Q = x[:, 0:1], x[:, 1:2]
            x = torch.cat([c * I - s * Q, s * I + c * Q], dim=1)
        # small CFO / phase slope: improves low-SNR/channel robustness without destroying source AWGN
        if torch.rand((), device=device) < 0.45:
            n = torch.arange(L, device=device, dtype=dtype).view(1, 1, L)
            w = (torch.rand(B, 1, 1, device=device, dtype=dtype) * 2.0 - 1.0) * 0.018 * math.pi
            ph = w * n
            c, s = torch.cos(ph), torch.sin(ph)
            I, Q = x[:, 0:1], x[:, 1:2]
            x = torch.cat([c * I - s * Q, s * I + c * Q], dim=1)
        # mild IQ imbalance and amplitude jitter
        if torch.rand((), device=device) < 0.30:
            gain_i = 1.0 + 0.04 * torch.randn(B, 1, 1, device=device, dtype=dtype)
            gain_q = 1.0 + 0.04 * torch.randn(B, 1, 1, device=device, dtype=dtype)
            x = torch.cat([x[:, 0:1] * gain_i, x[:, 1:2] * gain_q], dim=1)
        # extra weak noise: low-SNR consistency is mainly handled by baseline NCFA noise pair
        if torch.rand((), device=device) < 0.35:
            p = x.pow(2).mean(dim=(1, 2), keepdim=True).clamp_min(EPS)
            snr_db = torch.empty(B, 1, 1, device=device, dtype=dtype).uniform_(18.0, 30.0)
            noise_p = p / (10.0 ** (snr_db / 10.0))
            x = x + torch.randn_like(x) * torch.sqrt(noise_p)
        # circular shift only; no time masking because it hurts 16/64 under 128-point frames
        if torch.rand((), device=device) < 0.20:
            shifts = torch.randint(-4, 5, (B,), device=device)
            x = torch.stack([torch.roll(x[b], int(shifts[b].item()), dims=-1) for b in range(B)], dim=0)
        p = x.pow(2).mean(dim=(1, 2), keepdim=True).clamp_min(EPS)
        return x / torch.sqrt(p)

    def _temporal_pool(self, x):
        # Attention pooling is more stable than GAP only at low SNR; retain GAP by residual averaging.
        z = x.transpose(1, 2)  # B,L,C
        w = self.attn_pool(z).squeeze(-1)
        w = F.softmax(w, dim=1).unsqueeze(-1)
        attn = (z * w).sum(dim=1)
        avg = self.gap(x).squeeze(-1)
        return 0.65 * avg + 0.35 * attn

    def _encode(self, iq):
        iq_cplx = self.complex_iq(iq)
        iq_feat = self.iq_to_real(iq_cplx)
        iq_feat = self.ms_tcp_iq(iq_feat)

        ap = self.compute_ap(iq)
        diff_ap = compute_differential(ap)
        ap_feat = self.ap_fusion(ap, diff_ap)
        ap_feat = self.ms_tcp_ap(ap_feat)

        fused_seq = self.fusion(iq_feat, ap_feat)
        deep = self.blocks(fused_seq)
        conv_feat = self._temporal_pool(deep)

        raw_exp = self.stat_expert(iq)
        feat, expert_emb, reliability = self.expert_fusion(raw_exp, conv_feat)
        return feat, expert_emb, reliability

    def _classify(self, feat, expert_emb, reliability):
        logits = self.head(self.head_drop(feat))
        pair_in = torch.cat([feat, expert_emb, reliability], dim=1)
        # residual is bounded and reliability-gated. It is auxiliary, not a hard rule.
        qam_res = torch.tanh(self.qam_pair_head(pair_in)) * torch.clamp(self.qam_residual_max.abs(), 0.02, 0.25) * reliability
        psk_res = torch.tanh(self.psk_pair_head(pair_in)) * torch.clamp(self.psk_residual_max.abs(), 0.02, 0.20) * reliability
        logits = logits.clone()
        if logits.size(1) > 4:
            logits[:, 3:5] = logits[:, 3:5] + qam_res
        if logits.size(1) > 2:
            logits[:, 0:3] = logits[:, 0:3] + psk_res
        return logits

    def forward(self, iq, return_features=False, apply_rotation=False, return_all=False, return_contrast=False):
        if apply_rotation and self.training:
            iq = self.augment_iq(iq)
        feat, expert_emb, reliability = self._encode(iq)
        if return_features:
            return feat
        logits = self._classify(feat, expert_emb, reliability)
        if return_contrast:
            proj = F.normalize(self.proj_head(feat), dim=1)
            feat_rec = self.feat_decoder(feat)
            return logits, feat, proj, feat_rec
        if return_all:
            return logits, feat
        return logits


# =============================================================
# Factory
# =============================================================
def create_DualNCFA_Net(num_classes, signal_length=128, drop_rate=0.2, proj_dim=32, ncfa_hidden=64):
    return DualNCFA_Net(
        num_classes=num_classes,
        signal_length=signal_length,
        feat_dim=64,
        num_blocks=5,
        drop_rate=drop_rate,
        lambda_c=0.004,
        lambda_s=0.001,
        proj_dim=proj_dim,
        ncfa_hidden=ncfa_hidden,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(1)
    for L in (128,):
        m = create_DualNCFA_Net(num_classes=11, signal_length=L)
        x = torch.randn(3, 2, L)
        y = torch.tensor([3, 4, 1])
        logits, feat, proj, rec = m(x, return_contrast=True, apply_rotation=True)
        loss = m.center_loss_fn(feat, y) * m.lambda_c + m.sep_loss_fn(m.center_loss_fn.centers) * m.lambda_s
        print("L", L, "logits", tuple(logits.shape), "feat", tuple(feat.shape), "proj", tuple(proj.shape), "rec", tuple(rec.shape), "loss", float(loss))
