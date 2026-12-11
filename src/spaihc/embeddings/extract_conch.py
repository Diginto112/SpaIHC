#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from tqdm.auto import tqdm

try:
    import yaml
except Exception:
    yaml = None

from spaihc.stage1.models.load_model import ModelMixin
from spaihc.stage1.utils.constants import EMB_DICT

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def load_yaml_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    if yaml is None:
        raise RuntimeError("PyYAML is required to read config.yaml")
    with path.open("r") as f:
        obj = yaml.safe_load(f)
    return obj or {}


def list_images(image_dir: Path) -> list[Path]:
    return sorted([p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


def validate_unique_stems(image_paths: list[Path]) -> None:
    stems = [path.stem for path in image_paths]
    seen: set[str] = set()
    duplicates: set[str] = set()
    for stem in stems:
        if stem in seen:
            duplicates.add(stem)
        seen.add(stem)
    duplicates = sorted(duplicates)
    if duplicates:
        preview = ", ".join(duplicates[:10])
        raise ValueError(f"Image filenames must have unique stems. Duplicates: {preview}")


def build_raw_conch(config_path: Path, hf_token: str | None, device: torch.device,
                    use_lora: bool = False, partial_blocks: int | None = None):
    cfg = load_yaml_file(config_path)
    cfg["encoder"] = "conch"
    # For the raw-CONCH control, do not load the ST-aware stage-2 checkpoint.
    # Disable LoRA by default so the embedding is the original pretrained CONCH representation.
    cfg["use_lora"] = bool(use_lora)
    if partial_blocks is not None:
        cfg["partial_blocks"] = int(partial_blocks)

    mixin = ModelMixin()
    mixin.conf = cfg
    mixin.emb_dict = EMB_DICT
    img_model, img_transform, img_precision = mixin.get_img_model(
        cfg.get("encoder", "conch"),
        partial_blocks=int(cfg.get("partial_blocks", 1)),
        use_adapter=bool(cfg.get("use_adapter", False)),
        adapter_bottleneck=int(cfg.get("adapter_bottleneck", 256)),
        hf_token=hf_token,
    )
    img_model.to(device)
    img_model.eval()
    for p in img_model.parameters():
        p.requires_grad_(False)
    return img_model, img_transform, img_precision, cfg


def apply_transform(img_transform, pil_img: Image.Image) -> torch.Tensor:
    out = img_transform(pil_img)
    if isinstance(out, dict):
        for key in ["pixel_values", "image", "x"]:
            if key in out:
                out = out[key]
                break
    if isinstance(out, (list, tuple)):
        out = out[0]
    if not torch.is_tensor(out):
        raise TypeError(f"Image transform returned unsupported type: {type(out)}")
    if out.ndim == 4 and out.shape[0] == 1:
        out = out.squeeze(0)
    if out.ndim != 3:
        raise ValueError(f"Expected transformed image tensor [C,H,W], got shape {tuple(out.shape)}")
    return out


def forward_embedding(img_model, x: torch.Tensor) -> torch.Tensor:
    # Try the same interface as the ST-aware image model first.
    try:
        ret = img_model(x, decode=True, organ_id=None)
    except TypeError:
        try:
            ret = img_model(x, decode=True)
        except TypeError:
            ret = img_model(x)

    if isinstance(ret, dict):
        for key in ["z", "z_img", "image_embeds", "embedding", "emb", "features", "last_hidden_state", "pooler_output"]:
            if key in ret:
                z = ret[key]
                break
        else:
            raise KeyError(f"Could not find embedding key in output dict: {list(ret.keys())}")
    elif isinstance(ret, (list, tuple)):
        z = ret[0]
    else:
        z = ret

    if not torch.is_tensor(z):
        raise TypeError(f"Embedding output is not a tensor: {type(z)}")
    if z.ndim == 3:
        # Token sequence: average tokens.
        z = z.mean(dim=1)
    elif z.ndim > 3:
        z = z.reshape(z.shape[0], -1)
    return z


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract H&E embeddings with pretrained CONCH.")
    parser.add_argument("--config", required=True, help="Config yaml from the corresponding ST-aware encoder run.")
    parser.add_argument("--image-dir", "--image_dir", dest="image_dir", required=True, help="Directory containing H&E images.")
    parser.add_argument("--output-dir", "--out_dir", dest="out_dir", required=True, help="Directory for .npy embeddings.")
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--hf-token", "--hf_token", dest="hf_token", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-images", "--max_images", dest="max_images", type=int, default=None)
    parser.add_argument("--use-lora", "--use_lora", dest="use_lora", action="store_true", help="Enable LoRA for the raw CONCH control.")
    parser.add_argument("--partial-blocks", "--partial_blocks", dest="partial_blocks", type=int, default=None)
    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    img_model, img_transform, img_precision, cfg = build_raw_conch(
        Path(args.config), args.hf_token, device, use_lora=args.use_lora, partial_blocks=args.partial_blocks
    )

    image_paths = list_images(image_dir)
    if args.max_images is not None:
        image_paths = image_paths[: args.max_images]
    validate_unique_stems(image_paths)
    if not image_paths:
        raise ValueError(f"No images found in {image_dir}")

    wrote = 0
    skipped = 0
    first_shape = None
    batch_tensors = []
    batch_paths = []

    def flush_batch():
        nonlocal wrote, first_shape, batch_tensors, batch_paths
        if not batch_tensors:
            return
        x = torch.stack(batch_tensors, dim=0).to(device=device, dtype=img_precision, non_blocking=True)
        with torch.no_grad():
            z = forward_embedding(img_model, x)
        z = z.detach().float().cpu().numpy()
        for path, emb in zip(batch_paths, z):
            np.save(out_dir / f"{path.stem}.npy", emb.astype(np.float32))
            wrote += 1
            if first_shape is None:
                first_shape = tuple(emb.shape)
        batch_tensors = []
        batch_paths = []

    for path in tqdm(image_paths, desc=f"raw-conch embedding {image_dir.name}"):
        save_path = out_dir / f"{path.stem}.npy"
        if save_path.exists() and not args.overwrite:
            skipped += 1
            continue
        img = Image.open(path).convert("RGB")
        tensor = apply_transform(img_transform, img)
        batch_tensors.append(tensor)
        batch_paths.append(path)
        if len(batch_tensors) >= args.batch_size:
            flush_batch()
    flush_batch()

    meta = {
        "control": "raw_conch_no_alignment_finetuning",
        "config": str(Path(args.config).resolve()),
        "image_dir": str(image_dir.resolve()),
        "embedding_dim": list(first_shape) if first_shape is not None else None,
        "num_images": len(image_paths),
        "wrote": wrote,
        "skipped": skipped,
        "cfg_encoder": cfg.get("encoder"),
        "cfg_out_dim": cfg.get("out_dim"),
        "use_lora": bool(args.use_lora),
        "partial_blocks": cfg.get("partial_blocks"),
    }
    (out_dir / "embedding_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
