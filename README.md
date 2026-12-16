# SR-PDA

## 第 5 章实验代码（跨域调制识别 SR-PDA）

对应论文第 5 章 5.3–5.7 节。绘图风格与参数复用 `viz_metrics.py`，JSON 口径对齐
`baseline_dualncfa.py` / `train_sr_c2pda_merged.py`。所有对比方法均在**同一
DualNCFA-Net 主干**上实现（公平性协议）。

## 文件一览

| 文件 | 对应论文 | 说明 |
|---|---|---|
| `cd_utils.py` | — | 共享：数据集、模型加载、增广、原型、DA 损失基元、统一评估、JSON/npz |
| `da_baselines.py` | 5.2/5.3 | 10 种对比方法：Source-only / DAN / CORAL / DANN / CDAN / MCC / SHOT / PMSPDMC / AFLNet / Supervised |
| `run_compare.py` | 5.3 | 方法×目标域驱动，输出统一 JSON + npz + Table 5-2（含恢复率） |
| `plot_snr_compare.py` | 5.4 | 三目标域各一张多方法 SNR-Accuracy 曲线 |
| `plot_confusion_compare.py` | 5.5 | 混淆矩阵三联图 + Table 5-3 逐类召回 |
| `plot_tsne_compare.py` | 5.7 | 适应前后 t-SNE + 代理 A-距离 |
| `run_ablation.py` | 5.6 | 复用 SR-PDA 逐级关分量，Table 5-4 + 折线图 |
| `dump_source_features.py` | 5.7 | 可选：导出源域特征供 A-距离 |

> SR-PDA（本文）以已验证的 `train_sr_c2pda_merged.py` 为准。对比脚本通过
> `method=sr_pda` 加载其保存的权重做**统一口径**评估，不重训。

## 放置位置

把 `cross_domain/` 放到工程根目录（与 `train.py`、`viz_metrics.py`、`dataset/`、
`weights/`、`models/` 同级）。脚本会自动 `import viz_metrics` 与 DualNCFA 模型。

## 运行流程

### 0. 前置：源模型
```bash
# 用 train.py 在 AWGN 源域训练 DualNCFA-Net（或用已有权重）
python train.py --model_name DualNCFA_Net_TriExpert  # 产出 weights/..._baseline_best.pth
```

### 1. 训练 SR-PDA（本文方法，已验证）
```bash
python train_sr_c2pda_merged.py --variant v3 \
  --source_path dataset/modulation_dataset_AWGN.mat \
  --source_model weights/DualNCFA_Net_baseline_best.pth \
  --targets rayleigh:dataset/modulation_dataset_Rayleigh.mat \
            rician:dataset/modulation_dataset_Rician.mat \
            RayTracing:dataset/modulation_dataset_RayTracing.mat \
  --sig_size 128 --epochs_da 30 --save_dir results/DualNCFA_Net_sr_c2pda_v3
```

### 2. 跑对比方法 + SR-PDA 统一评估（5.3）
```bash
cd cross_domain
# 对比方法（含上下界）
python run_compare.py \
  --methods source_only dan coral dann cdan mcc shot pmspdmc aflnet supervised \
  --epochs_da 30
# 把 SR-PDA 已训练权重纳入统一评估
python run_compare.py --methods sr_pda \
  --srpda_dir results/DualNCFA_Net_sr_c2pda_v3 --srpda_suffix sr_c2pda_v3
```
产出：`results/cross_domain/{method}.json`、`npz/{method}_{tgt}.npz`、
`table_5_2_overall.csv`。

### 3. 逐 SNR 曲线（5.4）
```bash
python plot_snr_compare.py --targets rayleigh rician RayTracing --highlight SR-PDA
```

### 4. 混淆矩阵 + 逐类召回（5.5）
```bash
python plot_confusion_compare.py --methods source_only dann sr_pda \
  --targets rayleigh rician RayTracing --recall_target RayTracing
```

### 5. 特征可视化 + A-距离（5.7）
```bash
python dump_source_features.py            # 可选，供 A-距离
python plot_tsne_compare.py --targets rayleigh rician RayTracing \
  --source_npz results/cross_domain/npz/source_features.npz
```

### 6. 消融（5.6）
```bash
python run_ablation.py --script ../train_sr_c2pda_merged.py --epochs_da 30
# 已跑完只聚合出图： python run_ablation.py --aggregate_only
```

## 对比方法复现要点

- **DAN**：源 CE + 多核 RBF MMD（特征层，λ 退火）。
- **Deep CORAL**：源 CE + 特征协方差 Frobenius 距离。
- **DANN**：GRL + 域判别器，`alpha` 经典退火 `2/(1+e^{-10p})-1`。
- **CDAN**：多线性映射 `f⊗softmax(g)` + 熵加权（CDAN+E）。
- **MCC**：源 CE + 目标类别混淆矩阵非对角项最小化（熵加权、温度 T）。
- **SHOT**：无源；冻结分类头，IM（熵最小+多样性最大）+ 质心自监督伪标签。
- **PMSPDMC**：统一主干复现其 **CWMMD**（置信度加权 MMD + 类内−类间 MMD）+ 预测
  一致性（弱/强增广双视图，替代原文多分类器一致性）。多源多分支结构无法在单一
  共享主干逐字复现，故复现其判别准则并在注释标明。
- **AFLNet**：统一主干复现其相似性辅助（投影头对比）+ 置信度辅助（IM）+ 协同对齐
  （对抗 GRL + 教师 EMA 自训练）。
- **Supervised**：目标域真实标签监督微调，作为上界。

> 权重系数经 `run_compare.py` 的 `--*_lambda` 等暴露，可按验证集微调；默认值为
> 各方法常用取值。

## 备注

- 若对 SR-PDA 评估需叠加 TTA/校准以对齐论文主报告口径，用 `train_sr_c2pda_merged.py`
  的 `after_raw`/`after` 曲线（其 JSON 已含），或在 `run_compare` 中扩展 TTA 包装。
- 真机 LOS/NLOS 实测（5.10）：把采集数据整理为同格式 `.mat`，作为新的目标域传入
  `--targets los:... nlos:...` 即可复用全部脚本。
