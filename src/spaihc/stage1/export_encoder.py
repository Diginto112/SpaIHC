from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a compact ST-aware HE encoder package.")
    parser.add_argument("--alignment-checkpoint", "--stage2_ckpt", dest="alignment_checkpoint", required=True)
    parser.add_argument("--data-root", "--data_root", dest="data_root", required=True)
    parser.add_argument("--output-dir", "--out_dir", dest="out_dir", required=True)
    args = parser.parse_args()

    ckpt = torch.load(args.alignment_checkpoint, map_location="cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)

    export = {
        "vision_state_dict": ckpt.get("vision_state_dict", ckpt.get("state_dict", ckpt)),
        "config": ckpt.get("config", {}),
        "epoch": ckpt.get("epoch"),
        "train_metrics": ckpt.get("train_metrics"),
        "val_metrics": ckpt.get("val_metrics"),
    }
    torch.save(export, out_dir / "st_aware_he_encoder.pt")

    if "config" in ckpt:
        (out_dir / "config.yaml").write_text(yaml.safe_dump(ckpt["config"], sort_keys=False))
    for name in ("gene_panel.json", "organ_ids.json"):
        source_path = data_root / name
        if source_path.is_file():
            shutil.copy2(source_path, out_dir / name)
    if not (out_dir / "organ_ids.json").exists():
        (out_dir / "organ_ids.json").write_text(
            json.dumps({"Unknown": 0}, indent=2), encoding="utf-8"
        )
    if "gene_panel" in ckpt and not (out_dir / "gene_panel.json").exists():
        (out_dir / "gene_panel.json").write_text(json.dumps(ckpt["gene_panel"], indent=2))

    print(f"exported: {out_dir}")


if __name__ == "__main__":
    main()
