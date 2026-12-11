#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from diffusers import UNet2DConditionModel


def load_sharded_state(shard_dir: Path) -> dict:
    index_path = shard_dir / "unet_state_index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Missing index file: {index_path}")
    index = json.loads(index_path.read_text())
    shard_files = sorted(set(index["weight_map"].values()))
    state = {}
    for shard_name in shard_files:
        shard_path = shard_dir / shard_name
        print(f"loading {shard_path}")
        shard = torch.load(shard_path, map_location="cpu")
        state.update(shard)
        del shard
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description="Restore a standard diffusers UNet folder from low-memory shards.")
    parser.add_argument("--run_dir", required=True, help="Training output directory containing unet/config.json and unet_state_shards/.")
    parser.add_argument("--out_unet_dir", default=None, help="Output UNet folder. Default: <run_dir>/unet_restored")
    parser.add_argument("--safe_serialization", action="store_true", help="Save safetensors instead of PyTorch bin.")
    parser.add_argument("--max_shard_size", default="1GB")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    config_dir = run_dir / "unet"
    shard_dir = run_dir / "unet_state_shards"
    out_unet_dir = Path(args.out_unet_dir) if args.out_unet_dir else run_dir / "unet_restored"
    out_unet_dir.mkdir(parents=True, exist_ok=True)

    print(f"loading UNet config from {config_dir}")
    unet = UNet2DConditionModel.from_config(str(config_dir))
    state = load_sharded_state(shard_dir)
    missing, unexpected = unet.load_state_dict(state, strict=False)
    print(f"missing={len(missing)}, unexpected={len(unexpected)}")
    if missing:
        print("missing examples:", missing[:20])
    if unexpected:
        print("unexpected examples:", unexpected[:20])
    if missing or unexpected:
        raise RuntimeError("State dict did not match UNet config.")

    print(f"saving restored UNet to {out_unet_dir}")
    unet.save_pretrained(
        str(out_unet_dir),
        safe_serialization=bool(args.safe_serialization),
        max_shard_size=args.max_shard_size,
    )
    print("done")


if __name__ == "__main__":
    main()
