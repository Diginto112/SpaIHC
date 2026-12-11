#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Low-memory BCI virtual IHC evaluation.

This script evaluates existing pred/ folders against GT IHC images.
It is designed to avoid CPU/RAM spikes:
  - processes one method at a time;
  - processes one image pair at a time;
  - writes each method's per-image CSV immediately;
  - does not keep image arrays, DAB maps, or generated images in memory;
  - does not compute LPIPS/FID/KID in this low-memory version.

Metrics:
  - SSIM / PSNR
  - DAB p90 MAE, Pearson, Spearman, KL, JSD
  - IOD / mIOD / FOD metrics
  - class-wise DAB statistics
  - DAB-rule weak HER2 grading: Acc, Balanced Acc, Macro-F1, Weighted-F1, QWK, Ordinal MAE
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import pearsonr, spearmanr
from skimage.color import rgb2hed
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)
from tqdm import tqdm


VALID_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
HER2_TO_INT = {"0": 0, "1+": 1, "2+": 2, "3+": 3}
INT_TO_HER2 = {v: k for k, v in HER2_TO_INT.items()}


def list_images(folder: Path) -> List[Path]:
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS])


def parse_method(s: str) -> Tuple[str, Path]:
    if ":" not in s:
        raise ValueError(f"--method must be name:path, got {s}")
    name, path = s.split(":", 1)
    name = name.strip()
    if not name:
        raise ValueError(f"Empty method name in {s}")
    return name, Path(path)


def load_label_csv(path: Optional[str]) -> Dict[str, int]:
    if not path:
        return {}
    df = pd.read_csv(path)
    if "filename" not in df.columns or "label" not in df.columns:
        raise ValueError("label_csv must contain columns: filename,label")
    out = {}
    for _, row in df.iterrows():
        fname = str(row["filename"])
        label_raw = str(row["label"]).strip()
        if label_raw in HER2_TO_INT:
            out[fname] = HER2_TO_INT[label_raw]
        elif label_raw in {"0", "1", "2", "3"}:
            out[fname] = int(label_raw)
        else:
            raise ValueError(f"Unsupported label {label_raw} for {fname}")
    return out


def parse_her2_label(filename: str, label_map: Dict[str, int]) -> Optional[int]:
    if filename in label_map:
        return label_map[filename]
    stem = Path(filename).stem
    if stem in label_map:
        return label_map[stem]

    parts = re.split(r"[_\-\s]+", stem)
    for token in parts:
        token = token.strip()
        if token in HER2_TO_INT:
            return HER2_TO_INT[token]

    m = re.search(r"(?<![A-Za-z0-9])([0123]\+?)(?![A-Za-z0-9])", stem)
    if m:
        token = m.group(1)
        if token in HER2_TO_INT:
            return HER2_TO_INT[token]
        if token in {"0", "1", "2", "3"}:
            return int(token)
    return None


def pil_rgb(path: Path, resolution: int) -> Image.Image:
    return Image.open(path).convert("RGB").resize((resolution, resolution), Image.BICUBIC)


def safe_pearson(x: List[float], y: List[float]) -> float:
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(pearsonr(x, y)[0])


def safe_spearman(x: List[float], y: List[float]) -> float:
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(spearmanr(x, y)[0])


def dab_map_from_rgb(rgb_uint8: np.ndarray) -> np.ndarray:
    rgb_float = rgb_uint8.astype(np.float32) / 255.0
    hed = rgb2hed(rgb_float).astype(np.float32)
    dab = hed[:, :, 2]
    return np.maximum(dab, 0.0)


def dab_p90_score(dab: np.ndarray) -> float:
    q = float(np.quantile(dab, 0.90))
    vals = dab[dab >= q]
    if vals.size == 0:
        return float(np.mean(dab))
    return float(np.mean(vals))


def hist_kl_jsd(a: np.ndarray, b: np.ndarray, bins: int = 128) -> Tuple[float, float]:
    mx = float(max(np.max(a), np.max(b), 1e-6))
    upper = max(mx, 1e-3)
    pa, _ = np.histogram(a, bins=bins, range=(0.0, upper), density=False)
    pb, _ = np.histogram(b, bins=bins, range=(0.0, upper), density=False)
    pa = pa.astype(np.float64) + 1e-8
    pb = pb.astype(np.float64) + 1e-8
    pa /= pa.sum()
    pb /= pb.sum()
    kl = float(np.sum(pa * np.log(pa / pb)))
    m = 0.5 * (pa + pb)
    jsd = float(0.5 * np.sum(pa * np.log(pa / m)) + 0.5 * np.sum(pb * np.log(pb / m)))
    return kl, jsd


def od_metrics(rgb_uint8: np.ndarray) -> Tuple[float, float, float]:
    arr = rgb_uint8.astype(np.float32)
    od = -np.log10((arr + 1.0) / 256.0)
    iod = float(np.sum(od))
    miod = float(np.mean(od))
    fod = float(np.mean(np.power(np.maximum(od, 0), 1.8)))
    return iod, miod, fod


def build_file_list(gt_dir: Path, methods: List[Tuple[str, Path]], max_samples: int) -> List[Path]:
    gt_files = list_images(gt_dir)
    if max_samples and max_samples > 0:
        gt_files = gt_files[:max_samples]
    if not gt_files:
        raise RuntimeError(f"No GT images found in {gt_dir}")

    kept = []
    missing_report = {name: 0 for name, _ in methods}
    for gt in gt_files:
        ok = True
        for name, pred_dir in methods:
            if not (pred_dir / gt.name).exists():
                ok = False
                missing_report[name] += 1
        if ok:
            kept.append(gt)

    print("Common matched files:", len(kept))
    for name, nmiss in missing_report.items():
        if nmiss:
            print(f"  {name}: missing {nmiss} predictions among selected GT files")
    if not kept:
        raise RuntimeError("No common GT/pred filenames found across all methods.")
    return kept


def classwise_dab(labels: List[Optional[int]], real_scores: List[float], pred_scores: List[float]) -> Dict[str, dict]:
    out = {}
    for c in [0, 1, 2, 3]:
        idx = [i for i, y in enumerate(labels) if y == c]
        if not idx:
            out[INT_TO_HER2[c]] = {"n": 0, "real_mean": None, "pred_mean": None, "mae": None}
            continue
        rs = np.array([real_scores[i] for i in idx], dtype=np.float64)
        ps = np.array([pred_scores[i] for i in idx], dtype=np.float64)
        out[INT_TO_HER2[c]] = {
            "n": int(len(idx)),
            "real_mean": float(np.mean(rs)),
            "pred_mean": float(np.mean(ps)),
            "mae": float(np.mean(np.abs(ps - rs))),
        }
    return out


def ordering_violations(cw: Dict[str, dict]) -> Tuple[int, int]:
    vals = []
    for c in ["0", "1+", "2+", "3+"]:
        v = cw[c]["pred_mean"]
        vals.append(None if v is None else float(v))
    viol = 0
    total = 0
    for i in range(4):
        for j in range(i + 1, 4):
            if vals[i] is None or vals[j] is None:
                continue
            total += 1
            if vals[i] >= vals[j]:
                viol += 1
    return viol, total


def thresholds_from_real_class_means(cw: Dict[str, dict]) -> Optional[List[float]]:
    means = []
    for c in ["0", "1+", "2+", "3+"]:
        v = cw[c]["real_mean"]
        if v is None:
            return None
        means.append(float(v))
    return [(means[i] + means[i + 1]) / 2.0 for i in range(3)]


def assign_grade(score: float, thresholds: List[float]) -> int:
    if score < thresholds[0]:
        return 0
    if score < thresholds[1]:
        return 1
    if score < thresholds[2]:
        return 2
    return 3


def grading_metrics(labels: List[Optional[int]], pred_scores: List[float], thresholds: Optional[List[float]]):
    empty = {
        "HER2_Acc": float("nan"),
        "HER2_BalAcc": float("nan"),
        "HER2_MacroF1": float("nan"),
        "HER2_WeightedF1": float("nan"),
        "HER2_QWK": float("nan"),
        "HER2_OrdinalMAE": float("nan"),
    }
    if thresholds is None:
        return empty, None

    y_true, y_pred = [], []
    for y, s in zip(labels, pred_scores):
        if y is None:
            continue
        y_true.append(int(y))
        y_pred.append(assign_grade(float(s), thresholds))

    if len(y_true) == 0:
        return empty, None

    y_true_np = np.array(y_true, dtype=int)
    y_pred_np = np.array(y_pred, dtype=int)
    metrics = {
        "HER2_Acc": float(accuracy_score(y_true_np, y_pred_np)),
        "HER2_BalAcc": float(balanced_accuracy_score(y_true_np, y_pred_np)),
        "HER2_MacroF1": float(f1_score(y_true_np, y_pred_np, average="macro", labels=[0, 1, 2, 3], zero_division=0)),
        "HER2_WeightedF1": float(f1_score(y_true_np, y_pred_np, average="weighted", labels=[0, 1, 2, 3], zero_division=0)),
        "HER2_QWK": float(cohen_kappa_score(y_true_np, y_pred_np, weights="quadratic")),
        "HER2_OrdinalMAE": float(np.mean(np.abs(y_true_np - y_pred_np))),
    }
    cm = confusion_matrix(y_true_np, y_pred_np, labels=[0, 1, 2, 3])
    return metrics, cm


def evaluate_method(method_name, pred_dir, gt_files, out_dir, resolution, labels_by_file, bins):
    method_dir = out_dir / method_name
    method_dir.mkdir(parents=True, exist_ok=True)
    per_image_csv = method_dir / "per_image_metrics.csv"

    ssim_scores, psnr_scores = [], []
    dab_real_scores, dab_pred_scores = [], []
    dab_kls, dab_jsds = [], []
    iod_real, iod_pred, miod_real, miod_pred, fod_real, fod_pred = [], [], [], [], [], []
    labels = []

    fieldnames = [
        "filename", "label", "ssim", "psnr",
        "dab_real_p90", "dab_pred_p90", "dab_abs_diff", "dab_kl", "dab_jsd",
        "iod_real", "iod_pred", "iod_abs_diff",
        "miod_real", "miod_pred", "miod_abs_diff",
        "fod_real", "fod_pred", "fod_abs_diff",
    ]

    with per_image_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for gt_path in tqdm(gt_files, desc=f"Evaluating {method_name}"):
            pred_path = pred_dir / gt_path.name
            if not pred_path.exists():
                continue

            gt_img = pil_rgb(gt_path, resolution)
            pred_img = pil_rgb(pred_path, resolution)
            gt_np = np.asarray(gt_img, dtype=np.uint8)
            pred_np = np.asarray(pred_img, dtype=np.uint8)

            gt_gray = cv2.cvtColor(gt_np, cv2.COLOR_RGB2GRAY)
            pred_gray = cv2.cvtColor(pred_np, cv2.COLOR_RGB2GRAY)
            ssim_v = float(ssim(gt_gray, pred_gray))
            psnr_v = float(cv2.PSNR(gt_gray, pred_gray))

            gt_dab = dab_map_from_rgb(gt_np)
            pred_dab = dab_map_from_rgb(pred_np)
            real_p90 = dab_p90_score(gt_dab)
            pred_p90 = dab_p90_score(pred_dab)
            kl_v, jsd_v = hist_kl_jsd(gt_dab, pred_dab, bins=bins)

            iod_r, miod_r, fod_r = od_metrics(gt_np)
            iod_p, miod_p, fod_p = od_metrics(pred_np)

            label = parse_her2_label(gt_path.name, labels_by_file)

            ssim_scores.append(ssim_v)
            psnr_scores.append(psnr_v)
            dab_real_scores.append(real_p90)
            dab_pred_scores.append(pred_p90)
            dab_kls.append(kl_v)
            dab_jsds.append(jsd_v)
            iod_real.append(iod_r)
            iod_pred.append(iod_p)
            miod_real.append(miod_r)
            miod_pred.append(miod_p)
            fod_real.append(fod_r)
            fod_pred.append(fod_p)
            labels.append(label)

            writer.writerow({
                "filename": gt_path.name,
                "label": "" if label is None else INT_TO_HER2[int(label)],
                "ssim": ssim_v,
                "psnr": psnr_v,
                "dab_real_p90": real_p90,
                "dab_pred_p90": pred_p90,
                "dab_abs_diff": abs(pred_p90 - real_p90),
                "dab_kl": kl_v,
                "dab_jsd": jsd_v,
                "iod_real": iod_r,
                "iod_pred": iod_p,
                "iod_abs_diff": abs(iod_p - iod_r),
                "miod_real": miod_r,
                "miod_pred": miod_p,
                "miod_abs_diff": abs(miod_p - miod_r),
                "fod_real": fod_r,
                "fod_pred": fod_p,
                "fod_abs_diff": abs(fod_p - fod_r),
            })

            del gt_img, pred_img, gt_np, pred_np, gt_gray, pred_gray, gt_dab, pred_dab
            gc.collect()

    dab_real_arr = np.array(dab_real_scores, dtype=np.float64)
    dab_pred_arr = np.array(dab_pred_scores, dtype=np.float64)
    iod_real_arr = np.array(iod_real, dtype=np.float64)
    iod_pred_arr = np.array(iod_pred, dtype=np.float64)
    miod_real_arr = np.array(miod_real, dtype=np.float64)
    miod_pred_arr = np.array(miod_pred, dtype=np.float64)
    fod_real_arr = np.array(fod_real, dtype=np.float64)
    fod_pred_arr = np.array(fod_pred, dtype=np.float64)

    cw = classwise_dab(labels, dab_real_scores, dab_pred_scores)
    viol, total = ordering_violations(cw)
    thresholds = thresholds_from_real_class_means(cw)
    grade_metrics, cm = grading_metrics(labels, dab_pred_scores, thresholds)

    summary = {
        "method": method_name,
        "n": int(len(ssim_scores)),
        "SSIM": float(np.mean(ssim_scores)) if ssim_scores else float("nan"),
        "PSNR": float(np.mean(psnr_scores)) if psnr_scores else float("nan"),
        "DAB_MAE": float(np.mean(np.abs(dab_pred_arr - dab_real_arr))) if dab_real_scores else float("nan"),
        "DAB_Pearson": safe_pearson(dab_real_scores, dab_pred_scores),
        "DAB_Spearman": safe_spearman(dab_real_scores, dab_pred_scores),
        "DAB_KL": float(np.mean(dab_kls)) if dab_kls else float("nan"),
        "DAB_JSD": float(np.mean(dab_jsds)) if dab_jsds else float("nan"),
        "IOD_abs_diff": float(np.mean(np.abs(iod_pred_arr - iod_real_arr))) if iod_real else float("nan"),
        "IOD_Pearson": safe_pearson(iod_real, iod_pred),
        "mIOD_abs_diff": float(np.mean(np.abs(miod_pred_arr - miod_real_arr))) if miod_real else float("nan"),
        "mIOD_Pearson": safe_pearson(miod_real, miod_pred),
        "FOD_abs_diff": float(np.mean(np.abs(fod_pred_arr - fod_real_arr))) if fod_real else float("nan"),
        "FOD_Pearson": safe_pearson(fod_real, fod_pred),
        "OrderingViolations": int(viol),
        "OrderingTotalPairs": int(total),
        "HER2_thresholds": None if thresholds is None else [float(x) for x in thresholds],
    }
    summary.update(grade_metrics)

    result = {"summary": summary, "classwise_dab": cw}
    (method_dir / "results.json").write_text(json.dumps(result, indent=2, allow_nan=True), encoding="utf-8")
    pd.DataFrame([summary]).to_csv(method_dir / "summary.csv", index=False)

    if cm is not None:
        cm_df = pd.DataFrame(cm, index=["true_0", "true_1+", "true_2+", "true_3+"],
                             columns=["pred_0", "pred_1+", "pred_2+", "pred_3+"])
        cm_df.to_csv(method_dir / "confusion_generated_vs_label.csv")

    gc.collect()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt_dir", required=True)
    parser.add_argument("--method", action="append", required=True, help="name:pred_dir. Can be provided multiple times.")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--max_samples", type=int, default=500, help="Use <=0 for all GT images.")
    parser.add_argument("--label_csv", default=None)
    parser.add_argument("--bins", type=int, default=128)
    args = parser.parse_args()

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    cv2.setNumThreads(0)

    gt_dir = Path(args.gt_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    methods = [parse_method(x) for x in args.method]
    labels_by_file = load_label_csv(args.label_csv)
    max_samples = args.max_samples if args.max_samples and args.max_samples > 0 else 0

    gt_files = build_file_list(gt_dir, methods, max_samples=max_samples)
    (out_dir / "selected_files.json").write_text(json.dumps([p.name for p in gt_files], indent=2), encoding="utf-8")

    summaries = []
    for name, pred_dir in methods:
        print("=" * 80)
        print(f"Evaluating method: {name}")
        print(f"Prediction dir: {pred_dir}")
        summary = evaluate_method(name, pred_dir, gt_files, out_dir, args.resolution, labels_by_file, args.bins)
        summaries.append(summary)
        pd.DataFrame(summaries).to_csv(out_dir / "summary_partial.csv", index=False)
        gc.collect()

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summaries, indent=2, allow_nan=True), encoding="utf-8")

    print("\nFinal summary:")
    print(summary_df.to_string(index=False))
    print(f"\nSaved to: {out_dir}")


if __name__ == "__main__":
    main()
