# DualNCFA_Net.py
# ---------------------------------------------------------------
# Dual-modality NCFA Network (基于 TriNCFANet M4 消融配置: IQ + AP)
#
# 设计动机:
#   * M4 消融已表明 IQ + AP 双模态足以取得高精度, GAF 分支可省;
#   * 移除 GAF 后参数与算量大幅下降, 适合域适应阶段大批量训练;
#   * 双模态场景下 SHGF (要求 3 模态) 退化为单级门控,
#     此处升级为 CMGF (Cross-Modal Gated Fusion) -- 专为 2 模态设计的
#     双向门控融合, 通过 IQ→AP, AP→IQ 双向调制 + 残差捷径,
#     比单级门控更强;
#   * 保留 NCFA 框架 (噪声注入 + 监督对比 + 残差特征解码器),
#     用于源域基线训练时的鲁棒特征学习;
#   * 接口与 TriNCFANet 兼容: forward(..., return_features / return_all /
#     return_contrast / apply_rotation), 训练/评估代码可直接复用.
# ---------------------------------------------------------------

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from timm.models.layers import trunc_normal_


# =============================================================
# 复数卷积 (与 TriNCFANet 完全一致)
# =============================================================
class ComplexConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, bias=True):
        super().__init__()
        self.real_conv = nn.Conv1d(in_channels, out_channels, kernel_size,
                                   stride, padding, bias=bias)
        self.imag_conv = nn.Conv1d(in_channels, out_channels, kernel_size,
                                   stride, padding, bias=bias)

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
        return torch.cat([self.bn_real(x[:, :C, :]),
                          self.bn_imag(x[:, C:, :])], dim=1)


# =============================================================
# 差分 + 门控 AP 融合 (与 TriNCFANet 一致)
# =============================================================
class DDMNetGatedAPFusion(nn.Module):
    def __init__(self, out_ch=16):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv1d(6, 6, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        self.proj = nn.Sequential(
            nn.Conv1d(6, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, S, D):
        SD = torch.cat([S, D], dim=1)
        gate = self.gate(SD)
        GS = gate[:, :2, :] * S
        GD = gate[:, 2:, :] * D
        GOUT = torch.cat([GS, GD], dim=1)
        return self.proj(GOUT)


def compute_differential(ap):
    diff1 = ap[:, :, 1:] - ap[:, :, :-1]
    diff2 = (ap[:, :, 2:] - ap[:, :, :-2]) / 2.0
    diff1 = F.pad(diff1, (0, 1), mode='replicate')
    diff2 = F.pad(diff2, (1, 1), mode='replicate')
    return torch.cat([diff1, diff2], dim=1)


# =============================================================
# 主干模块 (与 TriNCFANet 一致)
# =============================================================
class DepthwiseConv(nn.Module):
    def __init__(self, in_channels, kernel_size, stride=1, padding=None):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.dwconv = nn.Conv1d(in_channels, in_channels, kernel_size, stride,
                                padding, groups=in_channels, bias=False)
        self.bn = nn.BatchNorm1d(in_channels)

    def forward(self, x):
        return self.bn(self.dwconv(x))


class MultiScaleConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dw1 = DepthwiseConv(dim, kernel_size=1)
        self.dw2 = DepthwiseConv(dim, kernel_size=3)
        self.dw3 = DepthwiseConv(dim, kernel_size=5)
        self.dw4 = DepthwiseConv(dim, kernel_size=7)
        self.dw5 = DepthwiseConv(dim, kernel_size=31)
        self.proj = nn.Sequential(
            nn.Conv1d(dim * 5, dim, 1),
            nn.BatchNorm1d(dim),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        out = torch.cat([self.dw1(x), self.dw2(x), self.dw3(x),
                         self.dw4(x), self.dw5(x)], dim=1)
        return self.proj(out)


class NoiseRobustAttention(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid()
        )
        self.threshold = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        B, C, L = x.shape
        y = self.avg_pool(x).view(B, C)
        attn = self.fc(y).view(B, C, 1)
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
        self.downsample = (DepthwiseConv(dim, kernel_size=3, stride=2)
                           if downsample else None)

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
        self.attn = nn.MultiheadAttention(dim, num_heads=2,
                                          batch_first=True, dropout=0.1)

    def forward(self, x):
        ms = torch.cat([c(x) for c in self.convs], dim=1)
        ms = self.fusion(ms)
        ms_T = ms.transpose(1, 2)
        out, _ = self.attn(ms_T, ms_T, ms_T)
        return out.transpose(1, 2) + x


class StatisticExtractor(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.gmp = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_dim * 3, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim)
        )

    def forward(self, x):
        mean = self.gap(x).squeeze(-1)
        max_val = self.gmp(x).squeeze(-1)
        x_sq = x ** 2
        var = self.gap(x_sq).squeeze(-1) - mean ** 2
        stats = torch.cat([mean, max_val, var], dim=1)
        return self.fc(stats)


# =============================================================
# Cross-Modal Gated Fusion (CMGF, 双模态专用)
# 设计:
#   stage 1: 用统计向量驱动的双向门控 (IQ→AP, AP→IQ);
#   stage 2: 拼接 + 通道压缩到 inner_dim;
#   - 与 SHGF 不同: SHGF 必须 3 模态先做副模融合再与主模融合;
#   - CMGF 直接做对称交互, 适配 2 模态.
# =============================================================
class CrossModalGatedFusion(nn.Module):
    def __init__(self, in_dim_iq, in_dim_ap, out_dim, hidden_dim=32):
        super().__init__()
        self.stat_iq = StatisticExtractor(in_dim_iq, hidden_dim)
        self.stat_ap = StatisticExtractor(in_dim_ap, hidden_dim)
        self.env_encoder = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        # 双向门控
        self.gate_iq = nn.Sequential(
            nn.Linear(hidden_dim, in_dim_iq),
            nn.Sigmoid()
        )
        self.gate_ap = nn.Sequential(
            nn.Linear(hidden_dim, in_dim_ap),
            nn.Sigmoid()
        )
        # 拼接后融合
        self.fuse = nn.Sequential(
            nn.Conv1d(in_dim_iq + in_dim_ap, out_dim, 1),
            nn.BatchNorm1d(out_dim),
            nn.ReLU(inplace=True)
        )
        # 残差捷径 (来自 IQ, 因为 IQ 是主模态)
        self.shortcut = nn.Conv1d(in_dim_iq, out_dim, 1)

    def forward(self, f_iq, f_ap):
        s_iq = self.stat_iq(f_iq)
        s_ap = self.stat_ap(f_ap)
        env = self.env_encoder(torch.cat([s_iq, s_ap], dim=1))
        g_iq = self.gate_iq(env).unsqueeze(-1)
        g_ap = self.gate_ap(env).unsqueeze(-1)
        f_iq_g = f_iq * g_iq
        f_ap_g = f_ap * g_ap
        fused = self.fuse(torch.cat([f_iq_g, f_ap_g], dim=1))
        return fused + self.shortcut(f_iq)


# =============================================================
# 损失函数 (与 TriNCFANet 一致)
# =============================================================
class CenterLoss(nn.Module):
    def __init__(self, num_classes, feat_dim):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim))

    def forward(self, features, labels):
        return ((features - self.centers[labels]).pow(2).sum(1) / 2.0).mean()


class ClassSeparationLoss(nn.Module):
    def __init__(self, margin=10.0):
        super().__init__()
        self.margin = margin

    def forward(self, centers):
        dist = torch.cdist(centers, centers, p=2)
        mask = ~torch.eye(centers.size(0), dtype=bool, device=centers.device)
        return F.relu(self.margin - dist[mask]).mean()


class SupConLoss(nn.Module):
    """监督对比损失 (Khosla et al., NeurIPS 2020)"""

    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, features, labels):
        device = features.device
        N = features.size(0)
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)

        sim = torch.matmul(features, features.T) / self.temperature
        sim_max, _ = torch.max(sim, dim=1, keepdim=True)
        sim = sim - sim_max.detach()

        eye_mask = torch.eye(N, device=device)
        pos_mask = mask * (1 - eye_mask)
        all_mask = 1 - eye_mask

        exp_sim = torch.exp(sim) * all_mask
        log_prob = sim - torch.log(exp_sim.sum(1, keepdim=True) + 1e-12)

        pos_count = pos_mask.sum(1).clamp(min=1)
        mean_log_prob = (pos_mask * log_prob).sum(1) / pos_count
        valid = (pos_mask.sum(1) > 0).float()
        loss = -(mean_log_prob * valid).sum() / valid.sum().clamp(min=1)
        return loss


class FeatureDecoder(nn.Module):
    """残差结构特征级去噪解码器."""

    def __init__(self, feat_dim, hidden=64, drop=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(drop),
            nn.Linear(hidden, feat_dim)
        )

    def forward(self, x):
        return x + self.net(x)


# =============================================================
# 主模型 DualNCFA_Net
# =============================================================
class DualNCFA_Net(nn.Module):
    """
    双模态 NCFA 网络: IQ + AP (基于 TriNCFANet 的 M4 消融).
      * 移除 GAF 分支
      * IQ-AP 之间用 CMGF 双向门控融合
      * 接口与 TriNCFANet 保持一致, 训练函数可直接复用
    """

    def __init__(self, num_classes=11, signal_length=1024,
                 feat_dim=64, num_blocks=5, drop_rate=0.2,
                 lambda_c=0.003, lambda_s=0.001,
                 proj_dim=32, ncfa_hidden=64):
        super().__init__()
        self.num_classes = num_classes
        self.signal_length = signal_length
        self.feat_dim = feat_dim
        stem_out = feat_dim // 4      # 16
        inner_dim = feat_dim // 2     # 32
        self.inner_dim = inner_dim

        # ---- Branch 1: IQ ----
        self.complex_iq = nn.Sequential(
            ComplexConv1d(1, stem_out, kernel_size=5, padding=2),
            ComplexBatchNorm1d(stem_out),
            nn.ReLU(inplace=True)
        )
        self.iq_to_real = nn.Conv1d(stem_out * 2, stem_out, kernel_size=1)
        self.ms_tcp_iq = MSTCPBlock(stem_out, kernel_sizes=(3, 5, 7))

        # ---- Branch 2: AP ----
        self.ap_fusion = DDMNetGatedAPFusion(out_ch=stem_out)
        self.ms_tcp_ap = MSTCPBlock(stem_out, kernel_sizes=(3, 5, 7))

        # ---- 双模态融合 (CMGF) ----
        self.fusion = CrossModalGatedFusion(
            in_dim_iq=stem_out, in_dim_ap=stem_out,
            out_dim=inner_dim, hidden_dim=32
        )

        # ---- 深层增强块 ----
        blocks = []
        for i in range(num_blocks):
            blocks.append(EnhancedMultiScaleBlock(
                inner_dim, use_glu=True, use_nra=True,
                downsample=(i in [1, 3])
            ))
        self.blocks = nn.Sequential(*blocks)

        # ---- 分类头 ----
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.head_drop = nn.Dropout(drop_rate)
        self.head = nn.Linear(inner_dim, num_classes)

        # ---- 投影头 (用于对比学习) ----
        self.proj_head = nn.Sequential(
            nn.Linear(inner_dim, inner_dim),
            nn.ReLU(inplace=True),
            nn.Linear(inner_dim, proj_dim)
        )

        # ---- Feature Decoder (NCFA RFD) ----
        self.feat_decoder = FeatureDecoder(inner_dim, hidden=ncfa_hidden, drop=0.1)

        # ---- λ ----
        self.register_buffer('lambda_c_val', torch.tensor(lambda_c))
        self.register_buffer('lambda_s_val', torch.tensor(lambda_s))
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

    def compute_ap(self, iq):
        I, Q = iq[:, 0, :], iq[:, 1, :]
        amp = (I ** 2 + Q ** 2 + 1e-8).sqrt()
        phase = torch.atan2(Q, I)
        return torch.stack([amp, phase], dim=1)

    def augment_iq(self, iq):
        """温和增强: 小噪声 + 90° 旋转 + 随机时间掩码."""
        if not self.training:
            return iq
        iq = iq + torch.randn_like(iq) * 0.01
        if np.random.rand() > 0.5:
            B = iq.size(0)
            k = np.random.randint(0, 4, B)
            cv = torch.tensor([1, 0, -1, 0], device=iq.device, dtype=iq.dtype)[k]
            sv = torch.tensor([0, 1, 0, -1], device=iq.device, dtype=iq.dtype)[k]
            I, Q = iq[:, 0, :], iq[:, 1, :]
            iq = torch.stack([
                cv.view(-1, 1) * I - sv.view(-1, 1) * Q,
                sv.view(-1, 1) * I + cv.view(-1, 1) * Q
            ], dim=1)
        if np.random.rand() < 0.12:
            B, C, L = iq.shape
            iq = iq.clone()
            ml = np.random.randint(int(L * 0.05), int(L * 0.12))
            st = np.random.randint(0, L - ml)
            iq[:, :, st:st + ml] = 0
        return iq

    def _encode(self, iq):
        # IQ 分支
        iq_cplx = self.complex_iq(iq)
        iq_feat = self.iq_to_real(iq_cplx)
        iq_feat = self.ms_tcp_iq(iq_feat)
        # AP 分支
        ap = self.compute_ap(iq)
        diff_ap = compute_differential(ap)
        ap_feat = self.ap_fusion(ap, diff_ap)
        ap_feat = self.ms_tcp_ap(ap_feat)
        # 融合
        fused = self.fusion(iq_feat, ap_feat)
        x = self.blocks(fused)
        feat = self.gap(x).squeeze(-1)
        return feat

    def forward(self, iq, return_features=False, apply_rotation=False,
                return_all=False, return_contrast=False):
        if apply_rotation and self.training:
            iq = self.augment_iq(iq)

        feat = self._encode(iq)

        if return_features:
            return feat

        logits = self.head(self.head_drop(feat))

        if return_contrast:
            proj = F.normalize(self.proj_head(feat), dim=1)
            feat_rec = self.feat_decoder(feat)
            return logits, feat, proj, feat_rec

        if return_all:
            return logits, feat

        return logits


# =============================================================
# 工厂函数
# =============================================================
def create_DualNCFA_Net(num_classes, signal_length=1024, drop_rate=0.2,
                        proj_dim=32, ncfa_hidden=64):
    """
    Args:
        num_classes:    分类数 (RML2016a / 自建数据集 = 11)
        signal_length:  信号长度 (源/目标域均为 1024)
        drop_rate:      分类头 dropout
        proj_dim:       对比学习投影维度
        ncfa_hidden:    FeatureDecoder hidden 维度
    """
    return DualNCFA_Net(
        num_classes=num_classes,
        signal_length=signal_length,
        feat_dim=64,
        num_blocks=5,
        drop_rate=drop_rate,
        lambda_c=0.003,
        lambda_s=0.001,
        proj_dim=proj_dim,
        ncfa_hidden=ncfa_hidden,
    )


# =============================================================
# 自检
# =============================================================
if __name__ == "__main__":
    def n_params(m):
        return sum(p.numel() for p in m.parameters() if p.requires_grad)

    print("=" * 70)
    print("Self-test: DualNCFA_Net")
    print("=" * 70)

    # 测试 L=1024 (新数据集)
    print("\n[L=1024, num_classes=11]")
    m = create_DualNCFA_Net(num_classes=11, signal_length=1024)
    x = torch.randn(2, 2, 1024)
    y = m(x)
    assert y.shape == (2, 11), y.shape
    m.train()
    logits, feat, proj, feat_rec = m(x, return_contrast=True, apply_rotation=True)
    print(f"  params      = {n_params(m):,}")
    print(f"  logits      = {logits.shape}")
    print(f"  feat        = {feat.shape}")
    print(f"  proj        = {proj.shape}")
    print(f"  feat_rec    = {feat_rec.shape}")

    # 测试 L=128 (兼容 RML2016a)
    print("\n[L=128, num_classes=11]")
    m = create_DualNCFA_Net(num_classes=11, signal_length=128)
    x = torch.randn(2, 2, 128)
    y = m(x)
    assert y.shape == (2, 11)
    print(f"  params      = {n_params(m):,}")

    print("\nAll self-tests PASSED.")
