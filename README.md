# SpaIHC

SpaIHC uses spatial transcriptomics (ST) to specialize an H&E encoder, then transfers that encoder to paired H&E-to-IHC diffusion training. The encoder learns from spot-matched H&E and expression in Stage 1. The frozen encoder and H&E image condition the diffusion U-Net in Stage 2. At deployment, both conditions are computed from H&E alone.

## Method at a glance

1. **Stage 1 representation pretraining** has two training steps. `stage1/train_omics.py` learns a gene-expression latent, then `stage1/train_alignment.py` aligns the matched H&E representation with that latent and trains an image-to-gene decoder.
2. **Encoder transfer** exports the Stage 1 H&E encoder. Embedding extraction writes one 512-dimensional `.npy` vector per image for either ST-aware SpaIHC or the raw CONCH comparison.
3. **Stage 2 virtual IHC generation** trains a latent diffusion U-Net on paired H&E and HER2 IHC images. The H&E latent supplies spatial structure, while the optional image embedding supplies one cross-attention token.
4. **Inference and evaluation** generate H&E-conditioned images and compare them with paired IHC references.

ST measurements are used only for Stage 1 training. They are not Stage 2 or inference inputs. The image embedding is one token for the whole tile and does not provide pixel-level molecular localization.

## Repository layout

```text
configs/stage1/         Stage 1 encoder settings
configs/stage2/         Reference dataset and experiment settings
scripts/                Training, export, embedding, and preparation entry points
src/spaihc/stage1/      Omics encoding, H&E–ST alignment, and gene evaluation
src/spaihc/embeddings/  Raw CONCH and ST-aware feature extraction
src/spaihc/stage2/      Diffusion training, inference, and UNet restoration
src/spaihc/evaluation/  Stain, HER2, and perceptual metrics
src/spaihc/data/        Image and embedding checks
```

## Setup

Use Python 3.11. Install the code and the dependency set for the work you plan to run.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[stage1,stage2,evaluation]'
```

Install `.[stage1]` for encoder training and feature extraction, or `.[stage2,evaluation]` for diffusion training and evaluation. Install PyTorch and its CUDA build suitable for the machine before starting a GPU run. CONCH is a gated model with separate access and use terms. Its official terms limit use to non-commercial academic research and do not permit checkpoint redistribution. Model weights and external datasets are not bundled.

The optional `hest-preprocessing` extra installs Scanpy, AnnData, SciPy, and scikit-learn for the H5AD normalization and gene-panel helpers.

The Stage 1 prepared HEST manifests and the paired BCI/MIST image directories are user-supplied inputs. HEST manifests must include aligned patch and expression-array indices. The repository does not include those data files or claim to reconstruct the original slide-to-spot extraction pipeline from raw slides.

The Stage 2 YAML files document the archived experiment setup. The launch scripts pass their training parameters directly to the trainer.

## Start here

- [Training guide](TRAINING.md) describes the Stage 1 and Stage 2 commands and expected data layouts.
- [Inference guide](INFERENCE.md) describes baseline and embedding-conditioned generation.
- [Evaluation guide](EVALUATION.md) describes the image and stain metrics.

## License and citation

SpaIHC source code is licensed under Apache-2.0. The Stage 2 trainer is adapted from the Hugging Face Diffusers InstructPix2Pix example and retains its upstream license notice. External model checkpoints and datasets have separate terms. Review [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) before obtaining or using them.

This repository snapshot contains no model weights, image/gene data, predictions, or experiment results. Historical run summaries in the paper do not guarantee that a new environment or run will reproduce the reported values.

Use the citation metadata in [CITATION.cff](CITATION.cff) when citing this software.
