# 第 5 章实验代码（5.3–5.7）

本代码包对应：

- 5.3 跨域分类总体性能对比
- 5.4 逐 SNR 性能分析
- 5.5 逐类别与混淆矩阵分析
- 5.6 消融实验
- 5.7 特征可视化分析

不包含超参数敏感性和复杂度/推理效率实验。

## 1. 关键修正

1. `run_compare.py` 为 **所有方法** 保存目标域 NPZ，而不是只保存 Source-only、DANN、AFLNet 和 SR-PDA。每个 NPZ 均包含预测、标签、SNR 和深层特征，因此所有对比方法都能生成混淆矩阵和 t-SNE。
2. 额外保存每个“方法–目标域”适应模型在源测试集上的特征，用于公平计算代理 A-距离。
3. `plot_confusion_compare.py` 不再绘制红框；每个方法、目标域、SNR 区间独立保存一张 PNG 和 PDF，绘图风格直接调用 `viz_metrics.plot_confusion`。
4. `plot_tsne_compare.py` 不使用子图；每个方法、目标域、SNR 条件分别保存类别 t-SNE 和源/目标域分布 t-SNE，同时保存坐标 CSV 与定量指标 CSV。
5. `run_ablation.py` 改为累计式消融，不再使用高度耦合的 M1/M2/M3 全组合。三目标域分别报告，不计算跨目标域平均准确率；默认使用 3 个随机种子，并输出逐类别、逐 SNR、PSK/QAM 混淆对、最低类召回等指标。
6. `train_sr_c2pda_merged.py` 将严格无标签的 raw 权重与可选最终权重分开保存。默认关闭会读取目标标签的校准，避免无意的数据泄漏。

## 2. 推荐运行顺序

### 2.1 训练严格无监督 SR-PDA

```bash
python train_sr_c2pda_merged.py \
  --variant v3 \
  --source_path dataset/modulation_dataset_AWGN.mat \
  --targets rayleigh:dataset/modulation_dataset_Rayleigh.mat \
            rician:dataset/modulation_dataset_Rician.mat \
            RayTracing:dataset/modulation_dataset_RayTracing.mat \
  --source_model weights/DualNCFA_Net_baseline_best.pth \
  --save_dir results/DualNCFA_Net_sr_c2pda_v3 \
  --epochs_da 30 --batch_size 256 \
  --tta 1 --tta_views 16 --use_swa 1 \
  --cal_objective off
```

严格 UDA 权重命名为：

```text
DualNCFA_Net_sr_c2pda_v3_<target>_raw.pth
```

`final.pth` 或旧式无后缀权重可能包含可选校准，只能单独作为诊断结果报告。

### 2.2 运行全部对比方法（5.3 数据生成）

```bash
python run_compare.py \
  --methods source_only dan coral dann cdan mcc shot pmspdmc aflnet sr_pda supervised \
  --source_model weights/DualNCFA_Net_baseline_best.pth \
  --srpda_dir results/DualNCFA_Net_sr_c2pda_v3 \
  --srpda_eval_mode raw_tta \
  --epochs_da 30 --epochs_sup 5 \
  --out_dir results/cross_domain
```

主要输出：

```text
results/cross_domain/<method>.json
results/cross_domain/npz/<method>_<target>.npz
results/cross_domain/npz/source_by_method/source_<method>_<target>.npz
results/cross_domain/table_5_2_overall.csv
results/cross_domain/overall_metrics_long.csv
results/cross_domain/per_class_metrics_long.csv
results/cross_domain/per_snr_metrics_long.csv
```

### 2.3 逐 SNR 分析（5.4）

```bash
python plot_snr_compare.py \
  --in_dir results/cross_domain \
  --out_dir results/cross_domain/figs
```

每个目标域保存一张多方法对比曲线，并输出 `per_snr_accuracy.csv` 和 `snr_band_metrics.csv`。

### 2.4 混淆矩阵与逐类别分析（5.5）

```bash
python plot_confusion_compare.py \
  --npz_dir results/cross_domain/npz \
  --out_dir results/cross_domain/figs \
  --methods source_only dan coral dann cdan mcc shot pmspdmc aflnet sr_pda supervised \
  --targets rayleigh rician RayTracing \
  --bands all low:-20:-6 mid:-4:4 high:6:18
```

每张图单独保存至：

```text
results/cross_domain/figs/confusion/<target>/cm_<method>_<target>_<band>.png
```

同时保存：

- `confusion_summary_metrics.csv`
- `per_class_metrics_by_band.csv`
- `confusion_matrix_long.csv`
- `table_5_3_recall_<target>.csv`

### 2.5 t-SNE 与特征分布分析（5.7）

```bash
python plot_tsne_compare.py \
  --npz_dir results/cross_domain/npz \
  --out_dir results/cross_domain/figs \
  --methods source_only dan coral dann cdan mcc shot pmspdmc aflnet sr_pda supervised \
  --targets rayleigh rician RayTracing \
  --bands all -10dB:-10 0dB:0 10dB:10
```

输出两类独立图片：

```text
tsne_class/<target>/tsne_class_<method>_<target>_<band>.png
tsne_domain/<target>/tsne_domain_<method>_<target>_<band>.png
```

并输出 `feature_visualization_metrics.csv`，其中包括：

- Silhouette score（越大越好）
- Davies–Bouldin index（越小越好）
- Calinski–Harabasz score（越大越好）
- 类间/类内距离比（越大越好）
- QPSK/8PSK、16QAM/64QAM 归一化分离度（越大越好）
- 代理 A-距离（越小越好）

### 2.6 累计式消融（5.6）

```bash
python run_ablation.py \
  --script train_sr_c2pda_merged.py \
  --source_model weights/DualNCFA_Net_baseline_best.pth \
  --epochs_da 30 \
  --seeds 42 43 44 \
  --out_root results/ablation_v3 \
  --resume
```

只聚合已经训练的权重：

```bash
python run_ablation.py --aggregate_only --out_root results/ablation_v3
```

累计阶段为：

1. A0 Source-only
2. A1 + 源域回放桥接
3. A2 + 分类器–原型联合后验伪标签
4. A3 + 组内后验去偏
5. A4 + 原型轴间隔和混淆对平衡硬伪标签
6. A5 + 组内软 CE 与组质量一致性
7. A6 完整训练（BPLA、分布多样性、平衡回放、SWA）
8. A7 完整训练 + 无标签 TTA（仅推理阶段，复用 A6 权重）

主要表格：

- `table_5_4_ablation_by_target.csv`：Rayleigh、Rician、RayTracing 分别列出准确率均值与标准差，无跨域平均列。
- `ablation_psk_qam_focus.csv`：PSK/QAM 混淆对召回、最低类召回和 Macro-F1。
- `ablation_per_class_recall.csv`：11 类逐类结果。
- `ablation_per_snr_accuracy.csv`：每个 SNR 点的结果。
- `ablation_stage_deltas.csv`：相邻累计阶段的配对增量、标准差和 95% 置信区间。

## 3. 如何解释“Full 与 M2M3 相同”

单次实验中 `Full` 与 `M2M3` 的总体准确率相同，不能直接证明 M1 无效，原因包括：

- 模块存在交互或功能冗余；M1 的收益可能已被 M2/M3 覆盖。
- 总体准确率会掩盖只作用于 QPSK/8PSK、16QAM/64QAM 的局部改善。
- 单个随机种子的差异可能小于训练方差。
- M1 可能改善最低类召回、Macro-F1 或某些 SNR 区间，同时牺牲容易类别，从而总体准确率不变。

更可靠的删减依据是：在多个随机种子和三个目标域上，加入该模块后，准确率、Macro-F1、PSK/QAM 召回、最低类召回和中高 SNR 准确率均稳定不升，且配对增量的置信区间不支持正增益。此时可以考虑减小其权重、只将联合后验用于样本筛选而不直接反向传播，或仅对高不确定度/易混类别自适应启用。

## 4. 结果真实性原则

消融脚本不会通过修改、平滑或筛选测试结果来“制造递增”。累计式设计、重复种子和结构指标的作用，是让每个模块的真实边际贡献更容易被观察；若某模块仍无增益，应在论文中如实讨论并据此简化方法。
