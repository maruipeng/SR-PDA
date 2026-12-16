# dump_source_features.py
# ---------------------------------------------------------------------------
# 可选: 导出源模型在源域 test split 上的特征, 供 plot_tsne_compare.py 计算代理
# A-距离 (--source_npz).
#
# 用法:
#   python dump_source_features.py \
#     --source_path dataset/modulation_dataset_AWGN.mat \
#     --source_model weights/DualNCFA_Net_baseline_best.pth \
#     --out results/cross_domain/npz/source_features.npz
# ---------------------------------------------------------------------------
import argparse
import torch

import cd_utils as U


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    ds = U.ChannelMatDataset(args.source_path)
    _, _, src_test = U.split_source(ds, args.seed)
    model = U.build_model(args.sig_size, device)
    U.load_state_flexible(args.source_model, model, device)
    preds, labels, snrs, feats = U.evaluate_snr(model, src_test, device,
                                                batch_size=512, collect_features=True)
    U.save_npz(args.out, preds, labels, snrs, feats)
    print(f"[Saved] {args.out}  (N={len(labels)}, feat_dim={feats.shape[1]})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source_path", type=str, default="dataset/modulation_dataset_AWGN.mat")
    p.add_argument("--source_model", type=str, default="weights/DualNCFA_Net_baseline_best.pth")
    p.add_argument("--out", type=str, default="results/cross_domain/npz/source_features.npz")
    p.add_argument("--sig_size", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    main(p.parse_args())
