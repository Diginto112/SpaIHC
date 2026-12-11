# Evaluation

The evaluation programs pair predictions with ground-truth IHC images by filename. Point them at the same held-out cases for every method.

## Stain, morphology, and HER2 metrics

```bash
python -m spaihc.evaluation.eval_stain_metrics \
  --gt_dir /path/to/heldout/IHC \
  --method baseline:/path/to/predictions/baseline/pred \
  --method raw_conch:/path/to/predictions/raw_conch/pred \
  --method staware_ours:/path/to/predictions/staware/pred \
  --method shuffled_staware:/path/to/predictions/shuffled/pred \
  --out_dir /path/to/evaluation/stain \
  --resolution 512 --max_samples 500
```

The script reports image similarity, stain deconvolution and DAB summaries, and filename-derived HER2 grades when labels are available. The resulting grade agreement is a reference-calibrated image-level measure.

## Perceptual metrics

```bash
python -m spaihc.evaluation.eval_perceptual_metrics \
  --gt_dir /path/to/heldout/IHC \
  --method baseline:/path/to/predictions/baseline/pred \
  --method raw_conch:/path/to/predictions/raw_conch/pred \
  --method staware_ours:/path/to/predictions/staware/pred \
  --method shuffled_staware:/path/to/predictions/shuffled/pred \
  --out_dir /path/to/evaluation/perceptual \
  --resolution 512 --max_samples 500 --batch_size 4 --device cuda
```

LPIPS/FID/KID dependencies are included in the `evaluation` extra. If an optional metric backend is absent in an existing environment, the script accepts `--skip_lpips` or `--skip_fid_kid`.

The scripts evaluate the files in the supplied ground-truth directory. Results that pool validation and test images should be labelled as pooled and should use matching pooled prediction directories.
