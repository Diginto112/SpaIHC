import argparse
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from diffusers import StableDiffusionInstructPix2PixPipeline, UNet2DConditionModel, DDIMScheduler


def list_images(d):
    d = Path(d)
    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    return sorted([p for p in d.iterdir() if p.suffix.lower() in exts])


def main():
    parser = argparse.ArgumentParser(description="Run Stage 2 virtual-IHC inference without an embedding token.")
    parser.add_argument("--base_model", default="botp/stable-diffusion-v1-5")
    parser.add_argument("--unet_dir", required=True)
    parser.add_argument("--he_dir", required=True)
    parser.add_argument("--ihc_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--max_samples", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_inference_steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--image_guidance_scale", type=float, default=1.0)
    parser.add_argument("--prompt", default="IHC")
    parser.add_argument("--dtype", default="bf16", choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    dtype = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }[args.dtype]

    out_dir = Path(args.out_dir)
    pred_dir = out_dir / "pred"
    pred_dir.mkdir(parents=True, exist_ok=True)

    he_paths = list_images(args.he_dir)
    if args.max_samples > 0:
        he_paths = he_paths[: args.max_samples]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    unet = UNet2DConditionModel.from_pretrained(args.unet_dir, torch_dtype=dtype)
    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        args.base_model,
        unet=unet,
        torch_dtype=dtype,
        safety_checker=None,
    )
    pipe.scheduler = DDIMScheduler.from_pretrained(args.base_model, subfolder="scheduler")
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    generator = torch.Generator(device=device).manual_seed(args.seed)

    for start in tqdm(range(0, len(he_paths), args.batch_size), desc="baseline inference"):
        batch_paths = he_paths[start : start + args.batch_size]
        images = [
            Image.open(p).convert("RGB").resize((args.resolution, args.resolution), Image.BICUBIC)
            for p in batch_paths
        ]
        prompts = [args.prompt] * len(images)

        with torch.inference_mode():
            outputs = pipe(
                prompt=prompts,
                image=images,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                image_guidance_scale=args.image_guidance_scale,
                generator=generator,
            ).images

        for p, img in zip(batch_paths, outputs):
            img.save(pred_dir / p.name)

    print("Saved predictions to:", pred_dir)
    print("n =", len(list(pred_dir.glob('*'))))


if __name__ == "__main__":
    main()
