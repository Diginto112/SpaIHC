#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
import PIL.Image
import torch
import torch.nn as nn
from diffusers import DDIMScheduler, StableDiffusionInstructPix2PixPipeline, UNet2DConditionModel
from skimage.metrics import structural_similarity as ssim
from tqdm.auto import tqdm


def list_images(directory: Path):
    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    return sorted([p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in exts])


def embedding_path(image_path: Path, embedding_dir: Path) -> Path:
    stem_path = embedding_dir / f"{image_path.stem}.npy"
    if stem_path.is_file():
        return stem_path
    return embedding_dir / f"{image_path.name}.npy"


def build_pairs(
    he_dir: Path,
    ihc_dir: Path,
    max_samples: int | None,
    pairing: str = "auto",
):
    he_files = list_images(he_dir)
    ihc_files = list_images(ihc_dir)
    if len(he_files) == 0:
        raise RuntimeError(f"No HE images found in {he_dir}")
    if len(ihc_files) == 0:
        raise RuntimeError(f"No IHC images found in {ihc_dir}")

    pairs = []
    missing = []
    if pairing == "sorted":
        if len(he_files) != len(ihc_files):
            raise ValueError("Sorted-order pairing requires the same number of H&E and IHC images.")
        pairs = list(zip(he_files, ihc_files))
    else:
        for he_path in he_files:
            ihc_path = ihc_dir / he_path.name
            if ihc_path.exists():
                pairs.append((he_path, ihc_path))
            else:
                missing.append(he_path.name)

    if missing:
        print(f"Skipped {len(missing)} HE files without same-name IHC targets. Examples: {missing[:5]}")

    if pairing == "auto" and not pairs and len(he_files) == len(ihc_files):
        print("No same-name pairs found. Using sorted-order pairing.")
        pairs = list(zip(he_files, ihc_files))

    if max_samples is not None and max_samples > 0:
        pairs = pairs[:max_samples]
    if len(pairs) == 0:
        raise RuntimeError("No validation pairs found.")
    return pairs


def load_projector(path: Path, device: torch.device, dtype: torch.dtype):
    ckpt = torch.load(path, map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "st_projector_state_dict" in ckpt:
        state = ckpt["st_projector_state_dict"]
    else:
        state = ckpt

    if "0.weight" not in state or "1.weight" not in state:
        raise RuntimeError(
            "Cannot infer ST projector structure. Expected keys like '0.weight' and '1.weight'. "
            f"Available keys: {list(state.keys())[:20]}"
        )
    st_dim = int(state["0.weight"].numel())
    cross_dim = int(state["1.weight"].shape[0])
    projector = nn.Sequential(nn.LayerNorm(st_dim), nn.Linear(st_dim, cross_dim))
    missing, unexpected = projector.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(f"Projector load warning: missing={missing}, unexpected={unexpected}")
    projector.eval().to(device=device, dtype=dtype)
    return projector, st_dim, cross_dim


def load_st_embeddings(image_paths, emb_dir: Path, device: torch.device, dtype: torch.dtype):
    embs = []
    missing = []
    for p in image_paths:
        emb_path = embedding_path(p, emb_dir)
        if not emb_path.exists():
            missing.append(str(emb_path))
            continue
        arr = np.asarray(np.load(emb_path), dtype=np.float32).reshape(-1)
        embs.append(torch.from_numpy(arr))
    if missing:
        raise FileNotFoundError("Missing ST embeddings, first examples: " + str(missing[:5]))
    dimensions = {embedding.numel() for embedding in embs}
    if len(dimensions) != 1:
        raise ValueError(f"Embedding dimensions differ across images: {sorted(dimensions)}")
    emb = torch.stack(embs, dim=0).to(device=device, dtype=dtype)
    return emb


def get_prompt_embeds(pipe, prompt: str, batch_size: int, device: torch.device, dtype: torch.dtype):
    tokenizer = pipe.tokenizer
    text_encoder = pipe.text_encoder
    inputs = tokenizer(
        [prompt] * batch_size,
        max_length=tokenizer.model_max_length,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    input_ids = inputs.input_ids.to(device)
    with torch.no_grad():
        embeds = text_encoder(input_ids)[0].to(dtype=dtype)
    return embeds


def make_panel(he_img, gt_img, pred_img, resolution: int):
    he_img = he_img.convert("RGB").resize((resolution, resolution))
    gt_img = gt_img.convert("RGB").resize((resolution, resolution))
    pred_img = pred_img.convert("RGB").resize((resolution, resolution))
    panel = PIL.Image.new("RGB", (resolution * 3, resolution), "white")
    panel.paste(he_img, (0, 0))
    panel.paste(gt_img, (resolution, 0))
    panel.paste(pred_img, (resolution * 2, 0))
    return panel


def compute_metrics(pred_dir: Path, pairs):
    ssim_scores = []
    psnr_scores = []
    for _, gt_path in tqdm(pairs, desc="metrics"):
        pred_path = pred_dir / gt_path.name
        if not pred_path.exists():
            print(f"Missing prediction: {pred_path}")
            continue
        gt = PIL.Image.open(gt_path).convert("RGB")
        pred = PIL.Image.open(pred_path).convert("RGB")
        if gt.size != pred.size:
            gt = gt.resize(pred.size)
        gt_gray = cv2.cvtColor(np.asarray(gt), cv2.COLOR_RGB2GRAY)
        pred_gray = cv2.cvtColor(np.asarray(pred), cv2.COLOR_RGB2GRAY)
        ssim_scores.append(float(ssim(gt_gray, pred_gray)))
        psnr_scores.append(float(cv2.PSNR(gt_gray, pred_gray)))
    if not ssim_scores:
        return {"ssim": float("nan"), "psnr": float("nan"), "n": 0}
    return {"ssim": float(np.mean(ssim_scores)), "psnr": float(np.mean(psnr_scores)), "n": len(ssim_scores)}


def load_sharded_state(shard_dir: Path) -> dict:
    index_path = shard_dir / "unet_state_index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Missing sharded UNet index: {index_path}")
    index = json.loads(index_path.read_text())
    shard_files = sorted(set(index["weight_map"].values()))
    state = {}
    for shard_name in shard_files:
        shard_path = shard_dir / shard_name
        print(f"loading UNet shard {shard_path}")
        shard = torch.load(shard_path, map_location="cpu")
        state.update(shard)
        del shard
    return state


def infer_run_dir(unet_dir: Path) -> Path:
    # Common case: <run_dir>/unet_restored or <run_dir>/unet
    if unet_dir.name in {"unet_restored", "unet"}:
        return unet_dir.parent
    return unet_dir


def load_unet_flexible(args, dtype: torch.dtype):
    unet_dir = Path(args.unet_dir)
    try:
        print(f"Loading trained UNet from diffusers directory: {unet_dir}")
        return UNet2DConditionModel.from_pretrained(str(unet_dir), torch_dtype=dtype)
    except Exception as e:
        print("Diffusers UNet loading failed; falling back to v4 shard loading.")
        print(f"Original error: {repr(e)}")

    run_dir = Path(args.run_dir) if args.run_dir else infer_run_dir(unet_dir)
    config_dir = Path(args.unet_config_dir) if args.unet_config_dir else run_dir / "unet"
    shard_dir = Path(args.unet_state_shard_dir) if args.unet_state_shard_dir else run_dir / "unet_state_shards"
    print(f"Loading UNet config from {config_dir}")
    print(f"Loading UNet state shards from {shard_dir}")
    unet = UNet2DConditionModel.from_config(str(config_dir))
    state = load_sharded_state(shard_dir)
    missing, unexpected = unet.load_state_dict(state, strict=False)
    print(f"UNet shard load: missing={len(missing)}, unexpected={len(unexpected)}")
    if missing:
        print("missing examples:", missing[:20])
    if unexpected:
        print("unexpected examples:", unexpected[:20])
    if missing or unexpected:
        raise RuntimeError("Sharded UNet state did not match config.")
    unet.to(dtype=dtype)
    return unet


def main():
    parser = argparse.ArgumentParser(description="Run Stage 2 inference with a per-tile image embedding.")
    parser.add_argument("--base_model", default=os.environ.get("SPAIHC_BASE_MODEL", "botp/stable-diffusion-v1-5"))
    parser.add_argument("--unet_dir", required=True, help="Diffusers UNet folder. If loading fails, v4 shard fallback is used.")
    parser.add_argument("--run_dir", default=None, help="Training run dir containing unet/ and unet_state_shards/. Optional fallback.")
    parser.add_argument("--unet_config_dir", default=None, help="Optional UNet config dir for shard fallback. Default: <run_dir>/unet.")
    parser.add_argument("--unet_state_shard_dir", default=None, help="Optional shard dir. Default: <run_dir>/unet_state_shards.")
    parser.add_argument("--st_projector", required=True)
    parser.add_argument("--st_embedding_dir", required=True)
    parser.add_argument("--he_dir", required=True)
    parser.add_argument("--ihc_dir", required=True)
    parser.add_argument(
        "--pairing",
        choices=["auto", "filename", "sorted"],
        default="auto",
        help="Pair by filename, use sorted-order fallback when no names match, or force sorted order.",
    )
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--prompt", default="IHC")
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--max_samples", type=int, default=64, help="Use <=0 for all pairs.")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--image_guidance_scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dtype", default="bf16", choices=["fp32", "fp16", "bf16"])
    args = parser.parse_args()

    max_samples = None if args.max_samples is not None and args.max_samples <= 0 else args.max_samples
    he_dir = Path(args.he_dir)
    ihc_dir = Path(args.ihc_dir)
    out_dir = Path(args.out_dir)
    pred_dir = out_dir / "pred"
    panel_dir = out_dir / "panels"
    pred_dir.mkdir(parents=True, exist_ok=True)
    panel_dir.mkdir(parents=True, exist_ok=True)

    if args.dtype == "bf16":
        dtype = torch.bfloat16
    elif args.dtype == "fp16":
        dtype = torch.float16
    else:
        dtype = torch.float32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pairs = build_pairs(he_dir, ihc_dir, max_samples=max_samples, pairing=args.pairing)
    print(f"Validation pairs: {len(pairs)}")

    unet = load_unet_flexible(args, dtype=dtype)
    print(f"Loading base pipeline from {args.base_model}")
    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        args.base_model,
        unet=unet,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.scheduler = DDIMScheduler.from_pretrained(args.base_model, subfolder="scheduler")
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    st_projector, st_dim, cross_dim = load_projector(Path(args.st_projector), device=device, dtype=dtype)
    print(f"Loaded ST projector: st_dim={st_dim}, cross_attention_dim={cross_dim}")

    generator = torch.Generator(device=device).manual_seed(args.seed)
    meta = {
        "base_model": args.base_model,
        "unet_dir": args.unet_dir,
        "run_dir": args.run_dir,
        "unet_config_dir": args.unet_config_dir,
        "unet_state_shard_dir": args.unet_state_shard_dir,
        "st_projector": args.st_projector,
        "st_embedding_dir": args.st_embedding_dir,
        "he_dir": args.he_dir,
        "ihc_dir": args.ihc_dir,
        "prompt": args.prompt,
        "resolution": args.resolution,
        "max_samples": args.max_samples,
        "batch_size": args.batch_size,
        "num_inference_steps": args.num_inference_steps,
        "guidance_scale": args.guidance_scale,
        "image_guidance_scale": args.image_guidance_scale,
        "seed": args.seed,
        "dtype": args.dtype,
        "st_dim": st_dim,
        "cross_attention_dim": cross_dim,
        "num_pairs": len(pairs),
    }

    for start in tqdm(range(0, len(pairs), args.batch_size), desc="generate"):
        batch_pairs = pairs[start:start + args.batch_size]
        he_paths = [p[0] for p in batch_pairs]
        gt_paths = [p[1] for p in batch_pairs]
        he_images = [PIL.Image.open(p).convert("RGB").resize((args.resolution, args.resolution)) for p in he_paths]

        with torch.no_grad():
            text_embeds = get_prompt_embeds(pipe, args.prompt, len(he_images), device=device, dtype=dtype)
            st_embeds = load_st_embeddings(he_paths, Path(args.st_embedding_dir), device=device, dtype=dtype)
            st_token = st_projector(st_embeds).unsqueeze(1)
            prompt_embeds = torch.cat([text_embeds, st_token], dim=1)

            neg_text = get_prompt_embeds(pipe, "", len(he_images), device=device, dtype=dtype)
            neg_st = torch.zeros_like(st_token)
            negative_prompt_embeds = torch.cat([neg_text, neg_st], dim=1)

            outputs = pipe(
                image=he_images,
                prompt_embeds=prompt_embeds,
                negative_prompt_embeds=negative_prompt_embeds,
                num_inference_steps=args.num_inference_steps,
                image_guidance_scale=args.image_guidance_scale,
                guidance_scale=args.guidance_scale,
                generator=generator,
            ).images

        for he_path, gt_path, pred in zip(he_paths, gt_paths, outputs):
            pred.save(pred_dir / gt_path.name)
            panel = make_panel(PIL.Image.open(he_path), PIL.Image.open(gt_path), pred, args.resolution)
            panel.save(panel_dir / gt_path.name)

    metrics = compute_metrics(pred_dir, pairs)
    meta.update(metrics)
    (out_dir / "metrics.txt").write_text(
        "\n".join([f"{k}: {v}" for k, v in meta.items()]) + "\n"
    )
    (out_dir / "metrics.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"Saved predictions to {pred_dir}")
    print(f"Saved panels to {panel_dir}")
    print(f"Saved metrics to {out_dir / 'metrics.txt'}")


if __name__ == "__main__":
    main()
