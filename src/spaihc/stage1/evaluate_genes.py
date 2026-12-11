from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from accelerate import Accelerator
from tqdm.auto import tqdm

from spaihc.stage1.data.hest_spot_dataset import HestSpotDataset
from spaihc.stage1.models.load_model import ModelMixin
from spaihc.stage1.utils.constants import EMB_DICT

from spaihc.stage1.common import batch_pearson, load_organ_ids, load_yaml, per_process_batch_size, seed_everything


def _gene_level_corr(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    pred = pred.astype(np.float64)
    target = target.astype(np.float64)
    pred = pred - pred.mean(axis=0, keepdims=True)
    target = target - target.mean(axis=0, keepdims=True)
    num = (pred * target).sum(axis=0)
    den = np.sqrt((pred ** 2).sum(axis=0) * (target ** 2).sum(axis=0))
    den[den == 0] = np.nan
    return num / den


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate H&E-to-gene reconstruction from an alignment checkpoint.")
    parser.add_argument("--config", required=True, help="Path to the Stage 1 encoder configuration.")
    parser.add_argument("--data-root", "--data_root", dest="data_root", required=True)
    parser.add_argument("--alignment-checkpoint", "--stage2_ckpt", dest="alignment_checkpoint", required=True)
    parser.add_argument("--manifest", default="manifest_test.csv")
    parser.add_argument("--output-csv", "--out_csv", dest="out_csv", required=True)
    parser.add_argument("--num-workers", "--num_workers", dest="num_workers", type=int, default=None)
    parser.add_argument("--hf-token", "--hf_token", dest="hf_token", default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    seed_everything(int(cfg.get("seed", 42)))
    accelerator = Accelerator()
    data_root = Path(args.data_root)
    gene_panel = json.loads((data_root / "gene_panel.json").read_text())

    mixin = ModelMixin()
    mixin.conf = cfg
    mixin.emb_dict = EMB_DICT
    mixin.organ_ids = load_organ_ids(data_root)
    img_model, img_transform, img_precision = mixin.get_img_model(
        cfg.get("encoder", "conch"),
        partial_blocks=int(cfg.get("partial_blocks", 1)),
        use_adapter=bool(cfg.get("use_adapter", False)),
        adapter_bottleneck=int(cfg.get("adapter_bottleneck", 256)),
        hf_token=args.hf_token,
    )
    ckpt = torch.load(args.alignment_checkpoint, map_location="cpu")
    state = ckpt.get("vision_state_dict", ckpt.get("state_dict", ckpt))
    state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = img_model.load_state_dict(state, strict=False)
    if accelerator.is_main_process:
        if missing:
            print(f"missing keys: {missing[:10]}")
        if unexpected:
            print(f"unexpected keys: {unexpected[:10]}")

    ds = HestSpotDataset(data_root / args.manifest, img_transform=img_transform, load_images=True, dummy_img_size=int(cfg.get("img_size", 224)))
    local_bs = per_process_batch_size(int(cfg.get("batch_size", 384)), accelerator.num_processes)
    num_workers = args.num_workers if args.num_workers is not None else int(cfg.get("workers", 4))
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=local_bs,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=num_workers > 0,
    )
    img_model, loader = accelerator.prepare(img_model, loader)
    img_model.eval()

    preds = []
    targets = []
    with torch.no_grad():
        for x_img, gene_dict, meta in tqdm(loader, disable=not accelerator.is_local_main_process, desc="eval"):
            x_img = x_img.to(accelerator.device, dtype=img_precision, non_blocking=True)
            x_gene = gene_dict["X"].to(accelerator.device, non_blocking=True)
            z_img, y_img = img_model(x_img, decode=True)
            preds.append(accelerator.gather_for_metrics(y_img.detach().float()).cpu().numpy())
            targets.append(accelerator.gather_for_metrics(x_gene.detach().float()).cpu().numpy())

    if accelerator.is_main_process:
        pred = np.concatenate(preds, axis=0)
        target = np.concatenate(targets, axis=0)
        corr = _gene_level_corr(pred, target)
        rows = []
        for i, gene in enumerate(gene_panel):
            rows.append({"gene": gene, "pcc": corr[i], "mse": float(np.mean((pred[:, i] - target[:, i]) ** 2))})
        out = pd.DataFrame(rows).sort_values("pcc", ascending=False)
        out_path = Path(args.out_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(out_path, index=False)
        target_genes = [g for g in cfg.get("plot_genes", []) if g in set(gene_panel)]
        print(f"overall_gene_pcc_mean={np.nanmean(corr):.4f}")
        if target_genes:
            print(out[out["gene"].isin(target_genes)].sort_values("gene").to_string(index=False))
        print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
