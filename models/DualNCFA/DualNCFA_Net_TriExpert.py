# -*- coding: utf-8 -*-
"""
DualNCFA_Net_triexpert_syncqam_v3plus_features.py

Tri-modal DualNCFA_Net for cross-channel automatic modulation classification.
It keeps the original DualNCFA_Net public API and adds a third expert-feature
modality inspired by mod_iq_sync_features_v15.py:
    1) IQ branch: complex convolution + MSTCP.
    2) AP branch: amplitude/phase + differential AP + MSTCP.
    3) Expert branch: differentiable/lightweight synchronization-aware features
       from normalized IQ, cumulants, phase/radial statistics, PSK/QAM template
       evidence, explicit 16QAM-vs-64QAM synchronized radial/axis evidence and conservative pair-logit correction heads.

v3+ feature-only change:
    The QAM expert no longer scores raw 2x128 samples as if every point were a symbol.
    Your generator uses RRC pulse shaping and qamSps=2, so raw samples include many
    transition points. That made 16QAM look artificially dense and pushed it to 64QAM.
    This version first applies a fixed RRC matched filter, blind timing selection by
    normalized |C42|, and then computes QAM ring/axis/template features only on
    symbol-spaced synchronized samples.

Usage with your existing baseline_dualncfa.py:
    - Option A: copy/rename this file to DualNCFA_Net.py, then run baseline_dualncfa.py unchanged.
    - Option B: in baseline_dualncfa.py, change the import to
        from DualNCFA_Net_triexpert import create_DualNCFA_Net, SupConLoss

The forward interface is intentionally compatible:
    model(x)
    model(x, return_features=True)
    model(x, return_all=True) -> logits, feat
    model(x, return_contrast=True) -> logits, feat, proj, feat_rec
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from timm.models.layers import trunc_normal_
except Exception:  # timm fallback
    def trunc_normal_(tensor, std=0.02):
        return nn.init.trunc_normal_(tensor, std=std)

EPS = 1e-8


# =============================================================
# Complex layers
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
        self.bn_real = nn.BatchNorm1d(num_features, eps, momentum)
        self.bn_imag = nn.BatchNorm1d(num_features, eps, momentum)

    def forward(self, x):
        C = x.size(1) // 2
        return torch.cat([self.bn_real(x[:, :C, :]), self.bn_imag(x[:, C:, :])], dim=1)


# =============================================================
# AP branch
# =============================================================
class DDMNetGatedAPFusion(nn.Module):
    def __init__(self, out_ch=16):
        super().__init__()
        self.gate = nn.Sequential(nn.Conv1d(6, 6, kernel_size=1, bias=False), nn.Sigmoid())
        self.proj = nn.Sequential(
            nn.Conv1d(6, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, S, D):
        SD = torch.cat([S, D], dim=1)
        gate = self.gate(SD)
        GS = gate[:, :2, :] * S
        GD = gate[:, 2:, :] * D
        return self.proj(torch.cat([GS, GD], dim=1))


def compute_differential(ap):
    diff1 = ap[:, :, 1:] - ap[:, :, :-1]
    diff2 = (ap[:, :, 2:] - ap[:, :, :-2]) / 2.0
    diff1 = F.pad(diff1, (0, 1), mode="replicate")
    diff2 = F.pad(diff2, (1, 1), mode="replicate")
    return torch.cat([diff1, diff2], dim=1)


# =============================================================
# Backbone blocks
# =============================================================
class DepthwiseConv(nn.Module):
    def __init__(self, in_channels, kernel_size, stride=1, padding=None):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.dwconv = nn.Conv1d(in_channels, in_channels, kernel_size, stride, padding, groups=in_channels, bias=False)
        self.bn = nn.BatchNorm1d(in_channels)

    def forward(self, x):
        return self.bn(self.dwconv(x))


class MultiScaleConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dw1 = DepthwiseConv(dim, 1)
        self.dw2 = DepthwiseConv(dim, 3)
        self.dw3 = DepthwiseConv(dim, 5)
        self.dw4 = DepthwiseConv(dim, 7)
        self.dw5 = DepthwiseConv(dim, 31)
        self.proj = nn.Sequential(
            nn.Conv1d(dim * 5, dim, 1),
            nn.BatchNorm1d(dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.proj(torch.cat([self.dw1(x), self.dw2(x), self.dw3(x), self.dw4(x), self.dw5(x)], dim=1))


class NoiseRobustAttention(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )
        self.threshold = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        B, C, _ = x.shape
        attn = self.fc(self.avg_pool(x).view(B, C)).view(B, C, 1)
        thr = self.threshold.abs().view(1, C, 1)
        x_den = torch.sign(x) * torch.clamp(x.abs() - thr, min=0.0)
        return x_den * attn


class EnhancedMultiScaleBlock(nn.Module):
    def __init__(self, dim, use_glu=True, use_nra=True, downsample=False):
        super().__init__()
        self.use_glu = use_glu
        if use_glu:
            self.glu = nn.Sequential(nn.Conv1d(dim, dim * 2, 1), nn.GLU(dim=1))
        self.msconv = MultiScaleConv(dim)
        self.nra = NoiseRobustAttention(dim) if use_nra else nn.Identity()
        self.downsample = DepthwiseConv(dim, 3, stride=2) if downsample else None

    def forward(self, x):
        if self.use_glu:
            x = self.glu(x)
        x = self.msconv(x)
        x = self.nra(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class MSTCPBlock(nn.Module):
    def __init__(self, dim, kernel_sizes=(3, 5, 7)):
        super().__init__()
        self.convs = nn.ModuleList([DepthwiseConv(dim, ks) for ks in kernel_sizes])
        self.fusion = nn.Conv1d(dim * len(kernel_sizes), dim, 1)
        self.attn = nn.MultiheadAttention(dim, num_heads=2, batch_first=True, dropout=0.1)

    def forward(self, x):
        ms = torch.cat([c(x) for c in self.convs], dim=1)
        ms = self.fusion(ms)
        out, _ = self.attn(ms.transpose(1, 2), ms.transpose(1, 2), ms.transpose(1, 2))
        return out.transpose(1, 2) + x


class StatisticExtractor(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.gmp = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_dim * 3, out_dim),
            nn.ReLU(inplace=True),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x):
        mean = self.gap(x).squeeze(-1)
        max_val = self.gmp(x).squeeze(-1)
        var = self.gap(x ** 2).squeeze(-1) - mean ** 2
        return self.fc(torch.cat([mean, max_val, var], dim=1))


# =============================================================
# Expert feature extraction
# =============================================================
def _make_psk(M: int, phase: float = 0.0) -> torch.Tensor:
    k = torch.arange(M, dtype=torch.float32)
    ang = 2 * math.pi * k / M + phase
    return torch.stack([torch.cos(ang), torch.sin(ang)], dim=1)


def _make_qam(M: int) -> torch.Tensor:
    side = int(round(math.sqrt(M)))
    levels = torch.arange(-(side - 1), side, 2, dtype=torch.float32)
    ii, qq = torch.meshgrid(levels, levels, indexing="ij")
    c = torch.stack([ii.reshape(-1), qq.reshape(-1)], dim=1)
    p = (c.pow(2).sum(1).mean()).sqrt().clamp(min=EPS)
    return c / p


def _rrc_taps(alpha: float = 0.25, span_symbols: int = 4, sps: int = 2) -> torch.Tensor:
    """Root-raised-cosine taps matching the MATLAB qam16/qam64 generator.

    MATLAB rcosdesign(alpha, span, sps) returns span*sps+1 taps.  The formula
    below is the standard RRC impulse response.  Exact tap values do not need to
    be bit-identical to MATLAB; the purpose is to suppress pulse-shaping
    transition samples before extracting QAM order features.
    """
    sps = int(max(2, sps))
    n = span_symbols * sps
    t = torch.arange(-n / 2, n / 2 + 1, dtype=torch.float32) / float(sps)
    h = torch.zeros_like(t)
    for i, ti in enumerate(t.tolist()):
        if abs(ti) < 1e-8:
            val = 1.0 + alpha * (4.0 / math.pi - 1.0)
        elif alpha > 0 and abs(abs(ti) - 1.0 / (4.0 * alpha)) < 1e-6:
            val = (alpha / math.sqrt(2.0)) * (
                (1 + 2 / math.pi) * math.sin(math.pi / (4 * alpha))
                + (1 - 2 / math.pi) * math.cos(math.pi / (4 * alpha))
            )
        else:
            num = math.sin(math.pi * ti * (1 - alpha)) + 4 * alpha * ti * math.cos(math.pi * ti * (1 + alpha))
            den = math.pi * ti * (1 - (4 * alpha * ti) ** 2)
            val = num / (den + EPS)
        h[i] = float(val)
    h = h / torch.sqrt(torch.sum(h * h) + EPS)
    return h



class SyncExpertFeatureExtractor(nn.Module):
    """Synchronization-aware expert features, optimized from v3 without changing losses.

    v3 already fixed the largest problem: QAM features must be extracted after RRC
    matched filtering and qamSps=2 timing selection.  The remaining instability is
    that low-SNR 16QAM/64QAM uses a single hard timing phase and a fixed-sigma
    template/ring score.  This v3+ extractor keeps the v3 interface but changes the
    feature extraction only:
      * two timing phases are both scored and exposed, instead of trusting one hard
        phase silently;
      * square-QAM phase is aligned by a low-cost grid-search on valid I/Q axis levels,
        not E[x^4];
      * 16QAM/64QAM evidence is reported with noise-aware residuals,
        axis-level residuals and rank/quantile statistics;
      * expert reliability features tell the MLP when constellation evidence is
        weak at low SNR, avoiding aggressive 16<->64 logit swings.
    """

    def __init__(self, hist_bins: int = 16, axis_bins: int = 16, sigma: float = 0.12):
        super().__init__()
        self.hist_bins = hist_bins
        self.axis_bins = axis_bins
        self.sigma = sigma
        self.register_buffer("bpsk", _make_psk(2, 0.0))
        self.register_buffer("qpsk", _make_psk(4, math.pi / 4))
        self.register_buffer("psk8", _make_psk(8, math.pi / 8))
        self.register_buffer("qam16", _make_qam(16))
        self.register_buffer("qam64", _make_qam(64))
        self.register_buffer("r2_centers", torch.linspace(0.0, 2.5, hist_bins))
        self.register_buffer("dphi_centers", torch.linspace(-math.pi, math.pi, hist_bins))
        self.register_buffer("axis_centers", torch.linspace(-1.35, 1.35, axis_bins))
        self.register_buffer("qam_rotations", torch.tensor([0.0, math.pi / 2, math.pi, 3 * math.pi / 2], dtype=torch.float32))
        self.register_buffer("zero_rotation", torch.tensor([0.0], dtype=torch.float32))
        # 16QAM normalized r^2: (2, 10, 18)/10 = 0.2, 1.0, 1.8.
        self.register_buffer("qam16_r2_centers", torch.tensor([0.2, 1.0, 1.8], dtype=torch.float32))
        # 64QAM normalized r^2 values under average power 42.
        self.register_buffer("qam64_r2_centers", torch.tensor([2, 10, 18, 26, 34, 50, 58, 74, 98], dtype=torch.float32) / 42.0)
        self.register_buffer("qam16_axis_abs_centers", torch.tensor([1.0, 3.0], dtype=torch.float32) / math.sqrt(10.0))
        self.register_buffer("qam64_axis_abs_centers", torch.tensor([1.0, 3.0, 5.0, 7.0], dtype=torch.float32) / math.sqrt(42.0))
        self.register_buffer("qam_axis_union_abs_centers", torch.tensor([
            1.0 / math.sqrt(42.0), 1.0 / math.sqrt(10.0), 3.0 / math.sqrt(42.0),
            5.0 / math.sqrt(42.0), 3.0 / math.sqrt(10.0), 7.0 / math.sqrt(42.0)
        ], dtype=torch.float32))
        # Only 8 angles in one square-QAM quadrant.  This is enough for robust
        # feature extraction and keeps training overhead reasonable.
        self.register_buffer("qam_phase_grid", torch.linspace(0.0, math.pi / 2, 9, dtype=torch.float32)[:-1])
        self.register_buffer("qam_rrc", _rrc_taps(alpha=0.25, span_symbols=4, sps=2))
        self.feature_names = self._build_feature_names(hist_bins, axis_bins)
        self.out_dim = len(self.feature_names)

    @staticmethod
    def _build_feature_names(hist_bins: int, axis_bins: int) -> List[str]:
        names = [
            "c20_abs", "c40_abs", "c42", "m6", "m8", "papr_db",
            "amp_mean", "amp_std", "amp_q10", "amp_q25", "amp_q50", "amp_q75", "amp_q90",
            "phase_conc_2", "phase_conc_4", "phase_conc_8",
            "qam_sync_c42", "qam_sync_score_margin", "qam_sync_score0", "qam_sync_score1",
            "qam_sync_entropy", "qam_sync_soft_score",
            "qam_sync_amp_mean", "qam_sync_amp_std", "qam_sync_r2_var",
            "qam_sync_papr_db", "qam_sync_outer_raw_ratio",
        ]
        names += [f"r2hist_{i:02d}" for i in range(hist_bins)]
        names += [f"dphist_{i:02d}" for i in range(hist_bins)]
        names += [f"qam16_r2ring_{i:02d}" for i in range(3)]
        names += [f"qam64_r2ring_{i:02d}" for i in range(9)]
        names += [
            "qam16_ring_ll", "qam64_ring_ll", "qam64_ring_ll_minus_16",
            "r2_tail_gt_1p90", "r2_tail_gt_2p05", "r2_low_inner",
            "axis_abs4_lev0", "axis_abs4_lev1",
            "axis_abs8_lev0", "axis_abs8_lev1", "axis_abs8_lev2", "axis_abs8_lev3",
            "axis8_eff_minus_axis4_eff", "axis_outer_gt_0p98",
        ]
        for mod in ["bpsk", "qpsk", "8psk", "qam16", "qam64"]:
            names += [f"{mod}_evm", f"{mod}_evm90", f"{mod}_soft_ll", f"{mod}_occ_eff"]
        names += [
            "evm_qpsk_minus_bpsk", "evm_8psk_minus_qpsk", "evm_64qam_minus_16qam",
            "ll_qpsk_minus_bpsk", "ll_8psk_minus_qpsk", "ll_64qam_minus_16qam",
            "occ_8psk_minus_qpsk", "occ_64qam_minus_16qam",
        ]
        names += [f"signed_I_{i:02d}" for i in range(axis_bins)]
        names += [f"signed_Q_{i:02d}" for i in range(axis_bins)]
        names += [
            "qam_t0_ring_delta", "qam_t1_ring_delta", "qam_timing_delta_mean",
            "qam_timing_delta_absdiff", "qam_timing_delta_soft",
            "qam_phase_grid_score", "qam_phase_grid_margin", "qam_phase_grid_entropy",
            "axis_res4", "axis_res8", "axis_res8_minus_res4",
            "axis_abs_mean", "axis_abs_std", "axis_abs_q10", "axis_abs_q25",
            "axis_abs_q50", "axis_abs_q75", "axis_abs_q90",
            "qam_r2_q05", "qam_r2_q10", "qam_r2_q25", "qam_r2_q50",
            "qam_r2_q75", "qam_r2_q90", "qam_r2_q95",
            "ring_res16", "ring_res64", "ring_res64_minus16",
            "ring_neff16", "ring_neff64", "ring_neff64_minus16",
            "qam16_evm_adapt", "qam64_evm_adapt", "evm64_minus16_adapt",
            "ll64_minus16_adapt", "occ64_minus16_adapt",
            "normalized_evm_delta", "normalized_ll_delta",
            "raw_amp_cv", "qam_amp_cv", "tail_stability",
            "timing_reliability", "phase_reliability", "expert_reliability",
        ]
        return names

    @staticmethod
    def _normalize(iq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.complex(iq[:, 0, :], iq[:, 1, :])
        x = x - torch.complex(x.real.mean(dim=1, keepdim=True), x.imag.mean(dim=1, keepdim=True))
        p = (x.real.pow(2) + x.imag.pow(2)).mean(dim=1, keepdim=True).clamp(min=EPS)
        x = x / torch.sqrt(p)
        return x, p.squeeze(1)

    @staticmethod
    def _normalize_complex(z: torch.Tensor) -> torch.Tensor:
        z = z - torch.complex(z.real.mean(dim=1, keepdim=True), z.imag.mean(dim=1, keepdim=True))
        p = (z.real.pow(2) + z.imag.pow(2)).mean(dim=1, keepdim=True).clamp(min=EPS)
        return z / torch.sqrt(p)

    @staticmethod
    def _complex_moment(x: torch.Tensor, k: int) -> torch.Tensor:
        return (x ** k).mean(dim=1)

    def _soft_hist(self, values: torch.Tensor, centers: torch.Tensor, sigma: float) -> torch.Tensor:
        v = values.unsqueeze(-1)
        c = centers.view(1, 1, -1).to(values.device, values.dtype)
        h = torch.exp(-0.5 * ((v - c) / sigma) ** 2).mean(dim=1)
        h = h / h.sum(dim=1, keepdim=True).clamp(min=EPS)
        return torch.sqrt(h + EPS)

    @staticmethod
    def _align_by_mpower(x: torch.Tensor, power: int) -> torch.Tensor:
        z = (x ** int(power)).mean(dim=1)
        phi = torch.angle(z) / float(power)
        return x * torch.exp(-1j * phi).unsqueeze(1)

    @staticmethod
    def _trim_mean(d: torch.Tensor, keep_ratio: float = 0.90) -> torch.Tensor:
        k = max(1, int(d.size(1) * keep_ratio))
        vals, _ = torch.topk(d, k=k, dim=1, largest=False, sorted=False)
        return vals.mean(dim=1)

    def _ring_loglik(self, r2: torch.Tensor, centers: torch.Tensor, sigma: float) -> torch.Tensor:
        c = centers.view(1, 1, -1).to(r2.device, r2.dtype)
        d2 = (r2.unsqueeze(-1) - c).pow(2)
        return torch.logsumexp(-0.5 * d2 / (sigma ** 2 + EPS), dim=2).mean(dim=1) - math.log(centers.numel())

    @staticmethod
    def _effective_bins(hist: torch.Tensor) -> torch.Tensor:
        ent = -(hist * torch.log(hist + EPS)).sum(dim=1)
        return torch.exp(ent) / float(hist.size(1))

    @staticmethod
    def _safe_quantiles(values: torch.Tensor, qs: Sequence[float]) -> List[torch.Tensor]:
        # Faster and more stable than repeated torch.quantile calls inside the
        # training loop.  Linear interpolation is not needed for robust evidence.
        vals, _ = torch.sort(values, dim=1)
        n = max(vals.size(1) - 1, 1)
        outs = []
        for q in qs:
            idx = int(round(float(q) * n))
            idx = max(0, min(idx, vals.size(1) - 1))
            outs.append(vals[:, idx])
        return outs

    def _nearest_residual(self, values: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
        c = centers.view(1, 1, -1).to(values.device, values.dtype)
        d2 = (values.unsqueeze(-1) - c).pow(2)
        return self._trim_mean(d2.min(dim=2).values, keep_ratio=0.90)

    def _template_metrics(self, x: torch.Tensor, const: torch.Tensor, power: int, sigma: float,
                          rotations: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c = torch.complex(const[:, 0].to(x.device), const[:, 1].to(x.device)).view(1, 1, 1, -1)
        if rotations is None:
            xr = self._align_by_mpower(x, power).unsqueeze(1)
        else:
            rot = rotations.to(device=x.device, dtype=x.real.dtype).view(1, -1, 1)
            xr = x.unsqueeze(1) * torch.exp(-1j * rot)
        d2 = (xr.unsqueeze(-1) - c).abs().pow(2)
        min_d2, idx = d2.min(dim=3)
        evm_r = torch.sqrt(min_d2.mean(dim=2).clamp(min=EPS))
        k = max(1, int(min_d2.size(2) * 0.90))
        vals, _ = torch.topk(min_d2, k=k, dim=2, largest=False, sorted=False)
        evm90_r = torch.sqrt(vals.mean(dim=2).clamp(min=EPS))
        ll_r = torch.logsumexp(-0.5 * d2 / (sigma ** 2 + EPS), dim=3).mean(dim=2) - math.log(const.size(0))
        one_hot = F.one_hot(idx, num_classes=const.size(0)).float().mean(dim=2)
        ent = -(one_hot * torch.log(one_hot + EPS)).sum(dim=2)
        occ_r = torch.exp(ent) / float(const.size(0))
        best = evm_r.argmin(dim=1, keepdim=True)
        evm = evm_r.gather(1, best).squeeze(1)
        evm90 = evm90_r.gather(1, best).squeeze(1)
        soft_ll = ll_r.gather(1, best).squeeze(1)
        occ_eff = occ_r.gather(1, best).squeeze(1)
        return evm, evm90, soft_ll, occ_eff

    def _phase_align_qam_grid(self, sym: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Low-cost QAM phase grid alignment.  Instead of E[x^4] or expensive
        # template likelihood over 64 points, rotate the symbols and choose the
        # angle that makes |I|/|Q| closest to the union of valid 16/64-QAM axis
        # levels.  This is robust at low SNR and avoids biasing toward 64QAM.
        grid = self.qam_phase_grid.to(device=sym.device, dtype=sym.real.dtype).view(1, -1, 1)
        xr = sym.unsqueeze(1) * torch.exp(-1j * grid)
        axis_abs = torch.cat([xr.real.abs(), xr.imag.abs()], dim=2)  # B,R,2L
        c = self.qam_axis_union_abs_centers.to(device=sym.device, dtype=sym.real.dtype).view(1, 1, 1, -1)
        res = (axis_abs.unsqueeze(-1) - c).pow(2).min(dim=3).values.mean(dim=2)
        score = -res
        best = score.argmax(dim=1)
        gather_idx = best.view(-1, 1, 1).expand(-1, 1, sym.size(1))
        aligned = xr.gather(1, gather_idx).squeeze(1)
        vals, _ = torch.topk(score, k=min(2, score.size(1)), dim=1, largest=True, sorted=True)
        margin = vals[:, 0] - vals[:, 1] if vals.size(1) > 1 else vals[:, 0].abs()
        w = F.softmax(score * 12.0, dim=1)
        ent = -(w * torch.log(w + EPS)).sum(dim=1) / math.log(float(score.size(1)))
        return aligned, vals[:, 0], margin, ent

    def _matched_filter_qam(self, x: torch.Tensor) -> torch.Tensor:
        taps = self.qam_rrc.to(device=x.device, dtype=x.real.dtype).view(1, 1, -1)
        pad = taps.size(-1) // 2
        xr = F.conv1d(x.real.unsqueeze(1), taps, padding=pad).squeeze(1)
        xi = F.conv1d(x.imag.unsqueeze(1), taps, padding=pad).squeeze(1)
        return torch.complex(xr, xi)

    @staticmethod
    def _norm_c42_for_timing(z: torch.Tensor) -> torch.Tensor:
        z = z - torch.complex(z.real.mean(dim=1, keepdim=True), z.imag.mean(dim=1, keepdim=True))
        p = (z.real.pow(2) + z.imag.pow(2)).mean(dim=1, keepdim=True).clamp(min=EPS)
        z = z / torch.sqrt(p)
        r2 = z.abs().pow(2)
        m20 = (z ** 2).mean(dim=1)
        m21 = r2.mean(dim=1)
        m42 = r2.pow(2).mean(dim=1)
        c42 = m42 - m20.abs().pow(2) - 2 * (m21 ** 2)
        return c42.abs() / (m21.pow(2) + EPS)

    def _timing_candidates(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        y = self._matched_filter_qam(x)
        if y.size(1) > 16:
            y = y[:, 4:-4]
        s0 = y[:, 0::2]
        s1 = y[:, 1::2]
        n = min(s0.size(1), s1.size(1))
        s0, s1 = s0[:, :n], s1[:, :n]
        s0 = self._normalize_complex(s0)
        s1 = self._normalize_complex(s1)
        score0 = self._norm_c42_for_timing(s0)
        score1 = self._norm_c42_for_timing(s1)
        scores = torch.stack([score0, score1], dim=1)
        w = F.softmax(scores * 3.0, dim=1)
        entropy = -(w * torch.log(w + EPS)).sum(dim=1) / math.log(2.0)
        soft_score = (w * scores).sum(dim=1)
        choose1 = (score1 > score0).view(-1, 1)
        sym = torch.where(choose1, s1, s0)
        score = torch.maximum(score0, score1)
        margin = (score0 - score1).abs()
        return sym, score, margin, s0, s1, score0, score1, entropy, soft_score

    def _qam_ring_delta(self, sym: torch.Tensor) -> torch.Tensor:
        r2 = sym.abs().pow(2)
        return self._ring_loglik(r2, self.qam64_r2_centers, sigma=0.16) - self._ring_loglik(r2, self.qam16_r2_centers, sigma=0.18)

    def forward(self, iq: torch.Tensor) -> torch.Tensor:
        x, _ = self._normalize(iq)
        amp = x.abs()
        r2 = amp.pow(2)
        m20 = self._complex_moment(x, 2)
        m40 = self._complex_moment(x, 4)
        m21 = r2.mean(dim=1)
        m42 = r2.pow(2).mean(dim=1)
        c40 = m40 - 3 * (m20 ** 2)
        c42 = m42 - m20.abs().pow(2) - 2 * (m21 ** 2)

        feats = [
            m20.abs() / (m21 + EPS),
            c40.abs() / (m21.pow(2) + EPS),
            c42.real / (m21.pow(2) + EPS),
            amp.pow(6).mean(dim=1) / (m21.pow(3) + EPS),
            amp.pow(8).mean(dim=1) / (m21.pow(4) + EPS),
            10.0 * torch.log10((r2.max(dim=1).values + EPS) / (r2.mean(dim=1) + EPS)),
            amp.mean(dim=1), amp.std(dim=1),
        ]
        for q in [0.10, 0.25, 0.50, 0.75, 0.90]:
            feats.append(torch.quantile(amp, q, dim=1))

        unit = x / (amp + EPS)
        for p in [2, 4, 8]:
            feats.append((unit ** p).mean(dim=1).abs())

        # QAM-specific synchronized candidates.
        qam_sym, qam_sync_score, qam_sync_margin, s0, s1, score0, score1, timing_entropy, soft_score = self._timing_candidates(x)
        qam_amp = qam_sym.abs()
        qam_r2 = qam_amp.pow(2)
        feats.extend([
            qam_sync_score,
            qam_sync_margin,
            score0,
            score1,
            timing_entropy,
            soft_score,
            qam_amp.mean(dim=1),
            qam_amp.std(dim=1),
            qam_r2.var(dim=1, unbiased=False),
            10.0 * torch.log10((qam_r2.max(dim=1).values + EPS) / (qam_r2.mean(dim=1) + EPS)),
            torch.sigmoid((r2 - 1.75) / 0.10).mean(dim=1),
        ])

        dphi = torch.angle(x[:, 1:] * torch.conj(x[:, :-1]))
        h_r2 = self._soft_hist(r2, self.r2_centers, sigma=0.12)
        h_dp = self._soft_hist(dphi, self.dphi_centers, sigma=0.22)
        feats.extend([h_r2, h_dp])

        # Square-QAM phase/grid alignment for all axis-level features.
        qam_common, phase_score, phase_margin, phase_entropy = self._phase_align_qam_grid(qam_sym)
        qam_common = self._normalize_complex(qam_common)
        qam_axis_abs = torch.cat([qam_common.real.abs(), qam_common.imag.abs()], dim=1)

        h16_ring = self._soft_hist(qam_r2, self.qam16_r2_centers, sigma=0.15)
        h64_ring = self._soft_hist(qam_r2, self.qam64_r2_centers, sigma=0.13)
        ring16_ll = self._ring_loglik(qam_r2, self.qam16_r2_centers, sigma=0.17)
        ring64_ll = self._ring_loglik(qam_r2, self.qam64_r2_centers, sigma=0.15)
        h_axis4 = self._soft_hist(qam_axis_abs, self.qam16_axis_abs_centers, sigma=0.060)
        h_axis8 = self._soft_hist(qam_axis_abs, self.qam64_axis_abs_centers, sigma=0.060)
        axis4_eff = self._effective_bins(h_axis4)
        axis8_eff = self._effective_bins(h_axis8)
        feats.extend([
            h16_ring, h64_ring,
            ring16_ll, ring64_ll, ring64_ll - ring16_ll,
            torch.sigmoid((qam_r2 - 1.90) / 0.08).mean(dim=1),
            torch.sigmoid((qam_r2 - 2.05) / 0.08).mean(dim=1),
            torch.sigmoid((0.12 - qam_r2) / 0.05).mean(dim=1),
            h_axis4, h_axis8,
            axis8_eff - axis4_eff,
            torch.sigmoid((qam_axis_abs - 0.98) / 0.045).mean(dim=1),
        ])

        bpsk = self._template_metrics(x, self.bpsk, 2, self.sigma)
        qpsk = self._template_metrics(x, self.qpsk, 4, self.sigma)
        psk8 = self._template_metrics(x, self.psk8, 8, self.sigma)
        # Use the grid-aligned QAM samples.  Passing zero_rotation disables another
        # E[x^4] alignment and keeps all QAM evidence in the same coordinate system.
        qam16 = self._template_metrics(qam_common, self.qam16, 4, sigma=0.16, rotations=self.zero_rotation)
        qam64 = self._template_metrics(qam_common, self.qam64, 4, sigma=0.16, rotations=self.zero_rotation)
        metrics = [bpsk, qpsk, psk8, qam16, qam64]
        for item in metrics:
            feats.extend(item)

        feats += [
            qpsk[0] - bpsk[0], psk8[0] - qpsk[0], qam64[0] - qam16[0],
            qpsk[2] - bpsk[2], psk8[2] - qpsk[2], qam64[2] - qam16[2],
            psk8[3] - qpsk[3], qam64[3] - qam16[3],
        ]

        h_I = self._soft_hist(qam_common.real.clamp(-1.35, 1.35), self.axis_centers, sigma=0.08)
        h_Q = self._soft_hist(qam_common.imag.clamp(-1.35, 1.35), self.axis_centers, sigma=0.08)
        feats.extend([h_I, h_Q])

        # New v3+ low-SNR robust QAM features.  These do not impose a decision by
        # themselves; they expose reliable statistics to the expert MLP.
        delta0 = self._qam_ring_delta(s0)
        delta1 = self._qam_ring_delta(s1)
        scores = torch.stack([score0, score1], dim=1)
        weights = F.softmax(scores * 3.0, dim=1)
        delta_soft = weights[:, 0] * delta0 + weights[:, 1] * delta1
        feats.extend([delta0, delta1, 0.5 * (delta0 + delta1), (delta0 - delta1).abs(), delta_soft])
        feats.extend([phase_score, phase_margin, phase_entropy])

        axis_res4 = self._nearest_residual(qam_axis_abs, self.qam16_axis_abs_centers)
        axis_res8 = self._nearest_residual(qam_axis_abs, self.qam64_axis_abs_centers)
        feats.extend([
            axis_res4, axis_res8, axis_res8 - axis_res4,
            qam_axis_abs.mean(dim=1), qam_axis_abs.std(dim=1),
        ])
        feats.extend(self._safe_quantiles(qam_axis_abs, [0.10, 0.25, 0.50, 0.75, 0.90]))
        feats.extend(self._safe_quantiles(qam_r2, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]))

        ring_res16 = self._nearest_residual(qam_r2, self.qam16_r2_centers)
        ring_res64 = self._nearest_residual(qam_r2, self.qam64_r2_centers)
        ring_neff16 = self._effective_bins(h16_ring)
        ring_neff64 = self._effective_bins(h64_ring)
        feats.extend([ring_res16, ring_res64, ring_res64 - ring_res16, ring_neff16, ring_neff64, ring_neff64 - ring_neff16])

        # Adaptive/broad QAM evidence without another expensive template pass.
        # Combine ring residual and axis residual; this remains meaningful when
        # AWGN makes nearest-constellation EVM too noisy.
        qam16_evm_adapt = torch.sqrt((ring_res16 + axis_res4).clamp(min=EPS))
        qam64_evm_adapt = torch.sqrt((ring_res64 + axis_res8).clamp(min=EPS))
        evm_delta_adapt = qam64_evm_adapt - qam16_evm_adapt
        ll_delta_adapt = (ring64_ll - ring16_ll) + 2.0 * (axis_res4 - axis_res8)
        occ_delta_adapt = (ring_neff64 - ring_neff16) + (axis8_eff - axis4_eff)
        evm_delta_norm = evm_delta_adapt / (qam64_evm_adapt + qam16_evm_adapt + EPS)
        ll_delta_norm = ll_delta_adapt / (ring64_ll.abs() + ring16_ll.abs() + 1.0)
        feats.extend([
            qam16_evm_adapt, qam64_evm_adapt, evm_delta_adapt,
            ll_delta_adapt, occ_delta_adapt, evm_delta_norm, ll_delta_norm,
        ])

        raw_amp_cv = amp.std(dim=1) / (amp.mean(dim=1).abs() + EPS)
        qam_amp_cv = qam_amp.std(dim=1) / (qam_amp.mean(dim=1).abs() + EPS)
        tail_a = torch.sigmoid((qam_r2 - 1.85) / 0.10).mean(dim=1)
        tail_b = torch.sigmoid((qam_r2 - 2.05) / 0.10).mean(dim=1)
        tail_stability = 1.0 - (tail_a - tail_b).abs()
        timing_reliability = torch.sigmoid(2.5 * qam_sync_margin) * (1.0 - timing_entropy).clamp(0.0, 1.0)
        phase_reliability = torch.sigmoid(2.0 * phase_margin) * (1.0 - phase_entropy).clamp(0.0, 1.0)
        expert_reliability = (timing_reliability * phase_reliability).sqrt()
        feats.extend([raw_amp_cv, qam_amp_cv, tail_stability, timing_reliability, phase_reliability, expert_reliability])

        out_parts = []
        for z in feats:
            if z.ndim == 1:
                out_parts.append(z.unsqueeze(1))
            else:
                out_parts.append(z)
        out = torch.cat(out_parts, dim=1)
        out = torch.nan_to_num(out, nan=0.0, posinf=10.0, neginf=-10.0)
        return out

class ExpertFeatureBranch(nn.Module):
    def __init__(self, input_dim: int, out_ch: int, hidden: int = 96, drop: float = 0.05):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, out_ch),
            nn.GELU(),
        )
        self.post = nn.Sequential(
            nn.Conv1d(out_ch, out_ch, 1, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True),
        )

    def encode(self, expert_vec: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.norm(expert_vec))

    def forward(self, expert_vec: torch.Tensor, length: int) -> torch.Tensor:
        z = self.encode(expert_vec)
        z = z.unsqueeze(-1).expand(-1, -1, length)
        return self.post(z)


# =============================================================
# Tri-modal fusion
# =============================================================
class TriModalGatedFusion(nn.Module):
    def __init__(self, in_dim_iq, in_dim_ap, in_dim_exp, out_dim, hidden_dim=48):
        super().__init__()
        self.stat_iq = StatisticExtractor(in_dim_iq, hidden_dim)
        self.stat_ap = StatisticExtractor(in_dim_ap, hidden_dim)
        self.stat_exp = StatisticExtractor(in_dim_exp, hidden_dim)
        self.env_encoder = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.gate_iq = nn.Sequential(nn.Linear(hidden_dim, in_dim_iq), nn.Sigmoid())
        self.gate_ap = nn.Sequential(nn.Linear(hidden_dim, in_dim_ap), nn.Sigmoid())
        self.gate_exp = nn.Sequential(nn.Linear(hidden_dim, in_dim_exp), nn.Sigmoid())
        self.fuse = nn.Sequential(
            nn.Conv1d(in_dim_iq + in_dim_ap + in_dim_exp, out_dim, 1),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(inplace=True),
        )
        self.shortcut = nn.Conv1d(in_dim_iq, out_dim, 1)
        # A small learnable residual for expert features prevents over-trusting
        # expert statistics early in source training.
        self.expert_scale = nn.Parameter(torch.tensor(0.12))

    def forward(self, f_iq, f_ap, f_exp):
        s_iq = self.stat_iq(f_iq)
        s_ap = self.stat_ap(f_ap)
        s_exp = self.stat_exp(f_exp)
        env = self.env_encoder(torch.cat([s_iq, s_ap, s_exp], dim=1))
        g_iq = self.gate_iq(env).unsqueeze(-1)
        g_ap = self.gate_ap(env).unsqueeze(-1)
        g_exp = self.gate_exp(env).unsqueeze(-1)
        fused = self.fuse(torch.cat([f_iq * g_iq, f_ap * g_ap, f_exp * g_exp * self.expert_scale], dim=1))
        return fused + self.shortcut(f_iq)


# =============================================================
# Losses
# =============================================================
class CenterLoss(nn.Module):
    """Center loss with an additional pair-axis margin for nested constellations.

    baseline_dualncfa.py already calls ``model.center_loss_fn(feat, y)``.
    Therefore the safest way to strengthen 16QAM/64QAM without editing the
    training script is to add a small source-supervised pair-axis margin here.
    It encourages samples from a confusing pair to lie on opposite sides of the
    source class-center axis.
    """

    def __init__(self, num_classes, feat_dim, pair_weight: float = 6.0, pair_margin: float = 0.75):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim))
        self.pair_weight = pair_weight
        self.pair_margin = pair_margin
        self.confusion_pairs = ((1, 2), (3, 4))  # QPSK/8PSK, 16QAM/64QAM

    def forward(self, features, labels):
        base = ((features - self.centers[labels]).pow(2).sum(1) / 2.0).mean()
        pair_terms = []
        for a, b in self.confusion_pairs:
            if b >= self.centers.size(0):
                continue
            mask = (labels == a) | (labels == b)
            if not torch.any(mask):
                continue
            ca, cb = self.centers[a], self.centers[b]
            axis = F.normalize(cb - ca, dim=0)
            mid = 0.5 * (ca + cb)
            f = features[mask]
            y = labels[mask]
            sign = torch.where(y == b, torch.ones_like(y, dtype=f.dtype), -torch.ones_like(y, dtype=f.dtype))
            score = torch.matmul(f - mid, axis)
            # Soft margin is smoother than hinge under label smoothing / noisy views.
            pair_terms.append(F.softplus(self.pair_margin - sign * score).mean())
        if pair_terms:
            return base + self.pair_weight * torch.stack(pair_terms).mean()
        return base


class ClassSeparationLoss(nn.Module):
    def __init__(self, margin=10.0):
        super().__init__()
        self.margin = margin

    def forward(self, centers):
        dist = torch.cdist(centers, centers, p=2)
        mask = ~torch.eye(centers.size(0), dtype=bool, device=centers.device)
        return F.relu(self.margin - dist[mask]).mean()


class SupConLoss(nn.Module):
    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        device = features.device
        N = features.size(0)
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)
        sim = torch.matmul(features, features.T) / self.temperature
        sim = sim - torch.max(sim, dim=1, keepdim=True)[0].detach()
        eye = torch.eye(N, device=device)
        pos = mask * (1 - eye)
        all_mask = 1 - eye
        exp_sim = torch.exp(sim) * all_mask
        log_prob = sim - torch.log(exp_sim.sum(1, keepdim=True) + 1e-12)
        pos_count = pos.sum(1).clamp(min=1)
        valid = (pos.sum(1) > 0).float()
        return -((pos * log_prob).sum(1) / pos_count * valid).sum() / valid.sum().clamp(min=1)


class FeatureDecoder(nn.Module):
    def __init__(self, feat_dim, hidden=64, drop=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(drop),
            nn.Linear(hidden, feat_dim),
        )

    def forward(self, x):
        return x + self.net(x)


# =============================================================
# Tri-modal network
# =============================================================
class DualNCFA_Net(nn.Module):
    def __init__(self, num_classes=11, signal_length=128, feat_dim=64, num_blocks=5,
                 drop_rate=0.2, lambda_c=0.004, lambda_s=0.001,
                 proj_dim=32, ncfa_hidden=64, expert_hidden=96):
        super().__init__()
        self.num_classes = num_classes
        self.signal_length = signal_length
        self.feat_dim = feat_dim
        stem_out = feat_dim // 4
        inner_dim = feat_dim // 2
        self.inner_dim = inner_dim

        # IQ branch.
        self.complex_iq = nn.Sequential(
            ComplexConv1d(1, stem_out, kernel_size=5, padding=2),
            ComplexBatchNorm1d(stem_out),
            nn.ReLU(inplace=True),
        )
        self.iq_to_real = nn.Conv1d(stem_out * 2, stem_out, kernel_size=1)
        self.ms_tcp_iq = MSTCPBlock(stem_out, kernel_sizes=(3, 5, 7))

        # AP branch.
        self.ap_fusion = DDMNetGatedAPFusion(out_ch=stem_out)
        self.ms_tcp_ap = MSTCPBlock(stem_out, kernel_sizes=(3, 5, 7))

        # Expert branch.
        self.expert_extractor = SyncExpertFeatureExtractor(hist_bins=16, axis_bins=16, sigma=0.12)
        self.expert_feature_names = list(self.expert_extractor.feature_names)
        self.expert_branch = ExpertFeatureBranch(
            input_dim=self.expert_extractor.out_dim,
            out_ch=stem_out,
            hidden=expert_hidden,
            drop=0.05,
        )

        # Tri-modal fusion.
        self.fusion = TriModalGatedFusion(
            in_dim_iq=stem_out,
            in_dim_ap=stem_out,
            in_dim_exp=stem_out,
            out_dim=inner_dim,
            hidden_dim=48,
        )

        blocks = []
        for i in range(num_blocks):
            blocks.append(EnhancedMultiScaleBlock(inner_dim, use_glu=True, use_nra=True, downsample=(i in [1, 3])))
        self.blocks = nn.Sequential(*blocks)

        self.gap = nn.AdaptiveAvgPool1d(1)
        self.expert_global = nn.Sequential(
            nn.LayerNorm(self.expert_extractor.out_dim),
            nn.Linear(self.expert_extractor.out_dim, inner_dim),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(inner_dim, inner_dim),
            nn.GELU(),
        )
        self.feature_fuse = nn.Sequential(
            nn.Linear(inner_dim * 2, inner_dim),
            nn.LayerNorm(inner_dim),
            nn.GELU(),
            nn.Dropout(drop_rate * 0.5),
        )
        # Pair-logit correction heads: trained by the ordinary CE loss because
        # their outputs are added to the final logits. They only change relative
        # scores inside confusing groups, so non-QAM classes are not globally lifted.
        self.psk_pair_head = nn.Sequential(
            nn.Linear(inner_dim, inner_dim), nn.GELU(), nn.Dropout(0.05), nn.Linear(inner_dim, 3)
        )
        self.qam_pair_head = nn.Sequential(
            nn.Linear(inner_dim, inner_dim), nn.GELU(), nn.Dropout(0.05), nn.Linear(inner_dim, 2)
        )
        # Conservative residual corrections.  v2 used a large QAM scale (0.85),
        # which fixed 64QAM but collapsed true 16QAM into 64QAM.  Start small
        # and zero-initialize the last pair layers so the base classifier first
        # learns stable class geometry from IQ/AP/sync-QAM features.
        self.psk_logit_scale = nn.Parameter(torch.tensor(0.18))
        self.qam_logit_scale = nn.Parameter(torch.tensor(0.22))
        self.head_drop = nn.Dropout(drop_rate)
        self.head = nn.Linear(inner_dim, num_classes)
        self.proj_head = nn.Sequential(
            nn.Linear(inner_dim, inner_dim),
            nn.ReLU(inplace=True),
            nn.Linear(inner_dim, proj_dim),
        )
        self.feat_decoder = FeatureDecoder(inner_dim, hidden=ncfa_hidden, drop=0.1)

        self.register_buffer("lambda_c_val", torch.tensor(lambda_c))
        self.register_buffer("lambda_s_val", torch.tensor(lambda_s))
        self.lambda_c = lambda_c
        self.lambda_s = lambda_s
        self.center_loss_fn = CenterLoss(num_classes, inner_dim)
        self.sep_loss_fn = ClassSeparationLoss(margin=10.0)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear)):
                trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        # Residual pair heads should not inject random 16/64 or PSK bias at epoch 0.
        for head in [self.psk_pair_head, self.qam_pair_head]:
            last = head[-1]
            if isinstance(last, nn.Linear):
                nn.init.zeros_(last.weight)
                nn.init.zeros_(last.bias)

    def compute_ap(self, iq):
        I, Q = iq[:, 0, :], iq[:, 1, :]
        amp = (I ** 2 + Q ** 2 + EPS).sqrt()
        phase = torch.atan2(Q, I)
        return torch.stack([amp, phase], dim=1)

    def augment_iq(self, iq):
        if not self.training:
            return iq
        iq = iq + torch.randn_like(iq) * 0.01
        if np.random.rand() > 0.5:
            B = iq.size(0)
            k = np.random.randint(0, 4, B)
            cv = torch.tensor([1, 0, -1, 0], device=iq.device, dtype=iq.dtype)[k]
            sv = torch.tensor([0, 1, 0, -1], device=iq.device, dtype=iq.dtype)[k]
            I, Q = iq[:, 0, :], iq[:, 1, :]
            iq = torch.stack([cv.view(-1, 1) * I - sv.view(-1, 1) * Q,
                              sv.view(-1, 1) * I + cv.view(-1, 1) * Q], dim=1)
        if np.random.rand() < 0.12:
            B, C, L = iq.shape
            iq = iq.clone()
            ml = np.random.randint(max(1, int(L * 0.05)), max(2, int(L * 0.12)))
            st = np.random.randint(0, max(1, L - ml))
            iq[:, :, st:st + ml] = 0
        return iq

    def extract_expert_features(self, iq: torch.Tensor) -> torch.Tensor:
        return self.expert_extractor(iq)

    def _encode(self, iq, return_modal_features: bool = False):
        L = iq.size(-1)
        iq_cplx = self.complex_iq(iq)
        iq_feat = self.iq_to_real(iq_cplx)
        iq_feat = self.ms_tcp_iq(iq_feat)

        ap = self.compute_ap(iq)
        diff_ap = compute_differential(ap)
        ap_feat = self.ap_fusion(ap, diff_ap)
        ap_feat = self.ms_tcp_ap(ap_feat)

        expert_vec = self.expert_extractor(iq)
        exp_feat = self.expert_branch(expert_vec, L)

        fused = self.fusion(iq_feat, ap_feat, exp_feat)
        x = self.blocks(fused)
        conv_feat = self.gap(x).squeeze(-1)
        expert_global = self.expert_global(expert_vec)
        feat = self.feature_fuse(torch.cat([conv_feat, expert_global], dim=1))
        if return_modal_features:
            return feat, {
                "iq": iq_feat, "ap": ap_feat, "expert_map": exp_feat,
                "expert_vec": expert_vec, "expert_global": expert_global,
                "conv_feat": conv_feat,
            }
        return feat

    def _apply_pair_logit_correction(self, logits: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        if logits.size(1) >= 5:
            logits = logits.clone()
            qam_corr = self.qam_pair_head(feat)
            qam_corr = qam_corr - qam_corr.mean(dim=1, keepdim=True)
            qam_scale = torch.clamp(self.qam_logit_scale, 0.0, 2.5)
            logits[:, 3:5] = logits[:, 3:5] + qam_scale * qam_corr
        if logits.size(1) >= 3:
            psk_corr = self.psk_pair_head(feat)
            psk_corr = psk_corr - psk_corr.mean(dim=1, keepdim=True)
            psk_scale = torch.clamp(self.psk_logit_scale, 0.0, 2.0)
            logits[:, 0:3] = logits[:, 0:3] + psk_scale * psk_corr
        return logits

    def forward(self, iq, return_features=False, apply_rotation=False, return_all=False,
                return_contrast=False, return_modal_features=False):
        if apply_rotation and self.training:
            iq = self.augment_iq(iq)

        if return_modal_features:
            feat, modal = self._encode(iq, return_modal_features=True)
        else:
            feat = self._encode(iq, return_modal_features=False)
            modal = None

        if return_features:
            if return_modal_features:
                return feat, modal
            return feat

        logits = self.head(self.head_drop(feat))
        logits = self._apply_pair_logit_correction(logits, feat)

        if return_contrast:
            proj = F.normalize(self.proj_head(feat), dim=1)
            feat_rec = self.feat_decoder(feat)
            if return_modal_features:
                return logits, feat, proj, feat_rec, modal
            return logits, feat, proj, feat_rec

        if return_all:
            if return_modal_features:
                return logits, feat, modal
            return logits, feat

        return logits


# =============================================================
# Factory function: keep the original name for baseline compatibility.
# =============================================================
def create_DualNCFA_Net(num_classes, signal_length=128, drop_rate=0.2, proj_dim=32,
                        ncfa_hidden=64, expert_hidden=96):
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
        expert_hidden=expert_hidden,
    )


if __name__ == "__main__":
    def n_params(m):
        return sum(p.numel() for p in m.parameters() if p.requires_grad)

    for L in [128]:
        print(f"[Self-test] L={L}")
        m = create_DualNCFA_Net(num_classes=11, signal_length=L)
        x = torch.randn(2, 2, L)
        y = m(x)
        assert y.shape == (2, 11), y.shape
        m.train()
        logits, feat, proj, feat_rec = m(x, return_contrast=True, apply_rotation=True)
        assert logits.shape == (2, 11)
        assert feat.shape[1] == 32
        ev = m.extract_expert_features(x)
        print("  params:", n_params(m), "expert_dim:", ev.shape[1], "feat:", feat.shape)
    print("All self-tests PASSED.")
