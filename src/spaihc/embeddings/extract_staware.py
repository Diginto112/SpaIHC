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


from spaihc.stage1.common import load_organ_ids
from spaihc.stage1.models.load_model import ModelMixin
from spaihc.stage1.utils.constants import EMB_DICT


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def load_yaml_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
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


def load_exported_encoder(encoder_ckpt: Path, config_path: Path | None, hf_token: str | None, device: torch.device):
    ckpt = torch.load(encoder_ckpt, map_location="cpu")
    if not isinstance(ckpt, dict):
        raise TypeError(f"Expected exported encoder checkpoint to be a dict, got {type(ckpt)}")

    cfg = ckpt.get("config", {}) or {}
    if config_path is not None:
        cfg_from_file = load_yaml_file(config_path)
        if cfg_from_file:
            cfg = cfg_from_file
    if not cfg:
        raise ValueError("No config found in the checkpoint or --config. Provide the exported config.yaml.")

    state = ckpt.get("vision_state_dict", ckpt.get("state_dict", ckpt))
    if not isinstance(state, dict):
        raise TypeError("Could not find a valid vision_state_dict/state_dict in exported encoder checkpoint")
    state = {str(k).replace("module.", ""): v for k, v in state.items()}

    mixin = ModelMixin()
    mixin.conf = cfg
    mixin.emb_dict = EMB_DICT
    mixin.organ_ids = load_organ_ids(encoder_ckpt.parent)
    img_model, img_transform, img_precision = mixin.get_img_model(
        cfg.get("encoder", "conch"),
        partial_blocks=int(cfg.get("partial_blocks", 1)),
        use_adapter=bool(cfg.get("use_adapter", False)),
        adapter_bottleneck=int(cfg.get("adapter_bottleneck", 256)),
        hf_token=hf_token,
    )
    missing, unexpected = img_model.load_state_dict(state, strict=False)
    print(f"loaded encoder: missing={len(missing)}, unexpected={len(unexpected)}")
    if missing:
        print("missing examples:", missing[:10])
    if unexpected:
        print("unexpected examples:", unexpected[:10])

    img_model.to(device)
    img_model.eval()
    return img_model, img_transform, img_precision, cfg


def apply_transform(img_transform, pil_img: Image.Image) -> torch.Tensor:
    out = img_transform(pil_img)
    if isinstance(out, dict):
        # Common names used by image processors/transforms.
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


def forward_embedding(img_model, x: torch.Tensor, organ_id=None) -> torch.Tensor:
    # The Stage-2 training code uses:
    #   z_img, y_img = img_model(x_img, decode=True, organ_id=organ_id)
    # We save z_img as the molecular-aware image embedding.
    try:
        ret = img_model(x, decode=True, organ_id=organ_id)
    except TypeError:
        try:
            ret = img_model(x, decode=True)
        except TypeError:
            ret = img_model(x)

    if isinstance(ret, dict):
        for key in ["z", "z_img", "embedding", "emb", "features"]:
            if key in ret:
                z = ret[key]
                break
        else:
            raise KeyError(f"Could not find embedding key in model output dict: {list(ret.keys())}")
    elif isinstance(ret, (list, tuple)):
        z = ret[0]
    else:
        z = ret

    if not torch.is_tensor(z):
        raise TypeError(f"Embedding output is not a tensor: {type(z)}")
    if z.ndim > 2:
        # Fallback for token/spatial outputs: global average all non-batch dimensions except channels when possible.
        z = z.reshape(z.shape[0], -1)
    return z


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract H&E embeddings with the exported ST-aware encoder.")
    parser.add_argument("--encoder-checkpoint", "--encoder_ckpt", dest="encoder_ckpt", required=True, help="Path to the exported encoder checkpoint.")
    parser.add_argument("--config", default=None, help="Path to exported config.yaml. If omitted, use ckpt['config'].")
    parser.add_argument("--image-dir", "--image_dir", dest="image_dir", required=True, help="Directory containing H&E images.")
    parser.add_argument("--output-dir", "--out_dir", dest="out_dir", required=True, help="Directory for .npy embeddings.")
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=32)
    parser.add_argument("--num-workers", "--num_workers", dest="num_workers", type=int, default=0, help="Reserved for compatibility; batching is performed in-process.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--hf-token", "--hf_token", dest="hf_token", default=None)
    parser.add_argument("--organ", default="Unknown", help="Organ name for an organ-token model.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-images", "--max_images", dest="max_images", type=int, default=None)
    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    img_model, img_transform, img_precision, cfg = load_exported_encoder(
        Path(args.encoder_ckpt),
        Path(args.config) if args.config else None,
        args.hf_token,
        device,
    )

    image_paths = list_images(image_dir)
    if args.max_images is not None:
        image_paths = image_paths[: args.max_images]
    validate_unique_stems(image_paths)
    if cfg.get("organ_token", False) and args.organ not in img_model.organ_ids:
        raise ValueError(f"Unknown organ {args.organ!r}. Available organs: {sorted(img_model.organ_ids)}")
    if len(image_paths) == 0:
        raise ValueError(f"No images found in {image_dir}")

    wrote = 0
    skipped = 0
    first_shape = None
    batch_tensors = []
    batch_paths = []

    organ_id = None
    if cfg.get("organ_token", False):
        organ_id = torch.full(
            (args.batch_size,), img_model.organ_ids[args.organ], dtype=torch.long, device=device
        )

    def flush_batch():
        nonlocal wrote, first_shape, batch_tensors, batch_paths
        if not batch_tensors:
            return
        x = torch.stack(batch_tensors, dim=0).to(device=device, dtype=img_precision, non_blocking=True)
        with torch.no_grad():
            batch_organ_id = organ_id[: x.shape[0]] if organ_id is not None else None
            z = forward_embedding(img_model, x, organ_id=batch_organ_id)
        z = z.detach().float().cpu().numpy()
        for path, emb in zip(batch_paths, z):
            save_path = out_dir / f"{path.stem}.npy"
            np.save(save_path, emb.astype(np.float32))
            wrote += 1
            if first_shape is None:
                first_shape = tuple(emb.shape)
        batch_tensors = []
        batch_paths = []

    for path in tqdm(image_paths, desc=f"embedding {image_dir.name}"):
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
        "encoder_ckpt": str(Path(args.encoder_ckpt).resolve()),
        "config": str(Path(args.config).resolve()) if args.config else "from_checkpoint",
        "image_dir": str(image_dir.resolve()),
        "embedding_dim": list(first_shape) if first_shape is not None else None,
        "num_images": len(image_paths),
        "wrote": wrote,
        "skipped": skipped,
        "cfg_encoder": cfg.get("encoder"),
        "cfg_out_dim": cfg.get("out_dim"),
    }
    (out_dir / "embedding_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
