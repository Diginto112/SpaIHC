#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Low-memory LPIPS / FID / KID evaluation for BCI virtual IHC predictions.

This script is intentionally separated from DAB/IOD/HER2 evaluation to avoid
RAM spikes. It processes one method at a time and feeds images to torchmetrics
in small batches.

Expected prediction naming:
    pred_dir/<same filename as GT IHC>

Run after installation with `python -m spaihc.evaluation.eval_perceptual_metrics`.
Pass each prediction directory with a repeated `--method name:prediction_dir`
argument.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm


VALID_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


def list_images(folder: Path) -> List[Path]:
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS])


def parse_method(s: str) -> Tuple[str, Path]:
    if ":" not in s:
        raise ValueError(f"--method must be name:path, got {s}")
    name, path = s.split(":", 1)
    return name.strip(), Path(path)


def build_common_files(gt_dir: Path, methods: List[Tuple[str, Path]], max_samples: int) -> List[Path]:
    gt_files = list_images(gt_dir)
    if max_samples and max_samples > 0:
        gt_files = gt_files[:max_samples]
    kept = []
    missing = {name: 0 for name, _ in methods}
    for gt in gt_files:
        ok = True
        for name, pred_dir in methods:
            if not (pred_dir / gt.name).exists():
                ok = False
                missing[name] += 1
        if ok:
            kept.append(gt)
    print(f"Common matched files: {len(kept)}")
    for k, v in missing.items():
        if v:
            print(f"  {k}: missing {v}")
    if not kept:
        raise RuntimeError("No common GT/pred files found.")
    return kept


def load_batch(paths: List[Path], resolution: int) -> torch.Tensor:
    arrs = []
    for p in paths:
        img = Image.open(p).convert("RGB").resize((resolution, resolution), Image.BICUBIC)
        arr = np.asarray(img, dtype=np.uint8)
        arrs.append(torch.from_numpy(arr).permute(2, 0, 1))
    return torch.stack(arrs, dim=0)  # uint8, [B,3,H,W]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt_dir", required=True)
    parser.add_argument("--method", action="append", required=True, help="name:pred_dir")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--max_samples", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--skip_lpips", action="store_true")
    parser.add_argument("--skip_fid_kid", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    torch.set_num_threads(1)

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    methods = [parse_method(x) for x in args.method]
    gt_files = build_common_files(Path(args.gt_dir), methods, args.max_samples)
    (out_dir / "selected_files.json").write_text(json.dumps([p.name for p in gt_files], indent=2))

    try:
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    except Exception as e:
        LearnedPerceptualImagePatchSimilarity = None
        print(f"LPIPS import failed: {repr(e)}")

    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
        from torchmetrics.image.kid import KernelInceptionDistance
    except Exception as e:
        FrechetInceptionDistance = None
        KernelInceptionDistance = None
        print(f"FID/KID import failed: {repr(e)}")

    summaries = []

    for method_name, pred_dir in methods:
        print("=" * 80)
        print(f"Evaluating {method_name}")
        method_out = out_dir / method_name
        method_out.mkdir(parents=True, exist_ok=True)

        lpips_metric = None
        fid_metric = None
        kid_metric = None

        if not args.skip_lpips:
            if LearnedPerceptualImagePatchSimilarity is None:
                raise RuntimeError("LPIPS unavailable. Install torchmetrics/lpips or run with --skip_lpips.")
            lpips_metric = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=False).to(device)
            lpips_metric.eval()

        if not args.skip_fid_kid:
            if FrechetInceptionDistance is None or KernelInceptionDistance is None:
                raise RuntimeError("FID/KID unavailable. Install torchmetrics[image] torch-fidelity or run with --skip_fid_kid.")
            fid_metric = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
            kid_metric = KernelInceptionDistance(feature=2048, subset_size=min(100, len(gt_files)), normalize=False).to(device)

        for start in tqdm(range(0, len(gt_files), args.batch_size), desc=f"{method_name} batches"):
            batch_gt = gt_files[start:start + args.batch_size]
            batch_pred = [pred_dir / p.name for p in batch_gt]

            real_uint8 = load_batch(batch_gt, args.resolution).to(device)
            pred_uint8 = load_batch(batch_pred, args.resolution).to(device)

            with torch.no_grad():
                if lpips_metric is not None:
                    # LPIPS expects float in [-1, 1] when normalize=False.
                    real_lpips = real_uint8.float() / 127.5 - 1.0
                    pred_lpips = pred_uint8.float() / 127.5 - 1.0
                    lpips_metric.update(pred_lpips, real_lpips)

                if fid_metric is not None:
                    fid_metric.update(real_uint8, real=True)
                    fid_metric.update(pred_uint8, real=False)
                    kid_metric.update(real_uint8, real=True)
                    kid_metric.update(pred_uint8, real=False)

            del real_uint8, pred_uint8
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

        summary = {"method": method_name, "n": len(gt_files)}

        if lpips_metric is not None:
            summary["LPIPS"] = float(lpips_metric.compute().detach().cpu())
            del lpips_metric

        if fid_metric is not None:
            summary["FID"] = float(fid_metric.compute().detach().cpu())
            kid_mean, kid_std = kid_metric.compute()
            summary["KID"] = float(kid_mean.detach().cpu())
            summary["KID_std"] = float(kid_std.detach().cpu())
            summary["KID_x1000"] = float(summary["KID"] * 1000.0)
            del fid_metric, kid_metric

        summaries.append(summary)
        pd.DataFrame([summary]).to_csv(method_out / "summary.csv", index=False)
        (method_out / "summary.json").write_text(json.dumps(summary, indent=2))
        pd.DataFrame(summaries).to_csv(out_dir / "summary_partial.csv", index=False)

        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    df = pd.DataFrame(summaries)
    df.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summaries, indent=2))
    print("\nFinal summary:")
    print(df.to_string(index=False))
    print(f"\nSaved to: {out_dir}")


if __name__ == "__main__":
    main()
