# Inference

Inference requires a trained Stage 2 run, the matching Stable Diffusion v1.5 base model, held-out H&E images, and (for conditioned methods) the matching per-image embedding files. None of those data or model weights are included.

H&E and IHC filenames should match when reference pairs are used for panel output or evaluation. Conditioned inference defaults to filename pairing, with a sorted-order fallback when no names match and both directories contain the same number of files. Use `--pairing filename` to require matching names or `--pairing sorted` to force sorted-order pairing. Embedding files are `<image-stem>.npy`, with a 512-dimensional vector per image. The conditioned loader also accepts legacy `<image-filename>.npy` names.

## H&E-only baseline

Restore the trained UNet shards to a Diffusers directory, then run baseline inference.

```bash
python -m spaihc.stage2.restore_unet \
  --run_dir /path/to/baseline_run \
  --out_unet_dir /path/to/baseline_run/unet_restored

python -m spaihc.stage2.infer_baseline \
  --base_model /path/to/stable-diffusion-v1-5 \
  --unet_dir /path/to/baseline_run/unet_restored \
  --he_dir /path/to/heldout/HE \
  --ihc_dir /path/to/heldout/IHC \
  --out_dir /path/to/predictions/baseline \
  --resolution 512 --max_samples 500 --batch_size 4 \
  --num_inference_steps 50 --guidance_scale 1.0 \
  --image_guidance_scale 1.0 --seed 0 --dtype bf16
```

## Embedding-conditioned methods

Conditioned inference reads the trained UNet shards and the projector saved by Stage 2 training.

```bash
python -m spaihc.stage2.infer_conditioned \
  --base_model /path/to/stable-diffusion-v1-5 \
  --unet_dir /path/to/staware_run/unet \
  --run_dir /path/to/staware_run \
  --st_projector /path/to/staware_run/st_projector.pt \
  --st_embedding_dir /path/to/heldout/st_embeddings \
  --he_dir /path/to/heldout/HE \
  --ihc_dir /path/to/heldout/IHC \
  --out_dir /path/to/predictions/staware \
  --resolution 512 --max_samples 500 --batch_size 4 \
  --num_inference_steps 50 --guidance_scale 1.0 \
  --image_guidance_scale 1.0 --seed 0 --dtype bf16
```

For raw CONCH, provide the raw-CONCH embedding directory and its matching trained run. The shuffled-ST-aware control uses its ST-aware projector and ordinary held-out embeddings. A nonpositive `--max_samples` processes all available pairs. Outputs are written to `<out_dir>/pred` and `<out_dir>/panels`.
