# Training

The workflow separates ST-supervised H&E representation learning (Stage 1) from paired-image virtual IHC generation (Stage 2). In Stage 1, the expression autoencoder is trained first, then its latent representation supervises H&E alignment. A selected alignment checkpoint is exported and converted to one H&E embedding per tile before it is used by a Stage 2 comparison run.

The shell wrappers assume an activated Python environment with the relevant extras installed. They do not install packages. Set PYTHONPATH=src or install the repository in editable mode as described in the README.

## Stage 1 data

Provide a prepared HEST data root with this layout:

```text
HEST_ROOT/
  manifest_train.csv
  manifest_val.csv
  manifest_test.csv
  gene_panel.json
  organ_ids.json                 # optional when organ_token is false
  patches/...
  genes/...
```

Each manifest needs patch_h5, patch_index, gene_npy, and gene_index. Relative data paths resolve against the manifest's directory. Patch HDF5 files contain an image array named img, imgs, images, or patches. Gene arrays are NumPy arrays with rows selected by gene_index. gene_panel.json is the ordered list of expression genes and must match those arrays.

The manifest, patch-array, and expression-array preparation is a prerequisite. Install the `hest-preprocessing` extra to use the supplied H5AD normalization and gene-panel helpers. The repository does not include a complete slide-to-spot image extraction and manifest-building program for raw HEST downloads.

### Train the expression encoder

```bash
export HEST_DATA_ROOT=/path/to/hest_prepared
export STAGE1_OMICS_OUTPUT_DIR=/path/to/outputs/stage1/omics
bash scripts/train_stage1_omics.sh
```

This writes best.pt, last.pt, and the resolved configuration. The reference configuration is configs/stage1/encoder.yaml.

### Align H&E and expression representations

```bash
export OMICS_CHECKPOINT=/path/to/outputs/stage1/omics/best.pt
export STAGE1_ALIGNMENT_OUTPUT_DIR=/path/to/outputs/stage1/alignment
bash scripts/train_stage1_alignment.sh
```

This step loads CONCH. Access to the gated model and a compatible conch installation are required. The checkpoint stores the adapted visual encoder and the expression decoder. The selected checkpoint can be evaluated on a manifest with python -m spaihc.stage1.evaluate_genes --help.

### Export the image encoder and extract embeddings

```bash
export ALIGNMENT_CHECKPOINT=/path/to/outputs/stage1/alignment/best.pt
export HEST_DATA_ROOT=/path/to/hest_prepared
export STAWARE_ENCODER_DIR=/path/to/outputs/stage1/encoder
bash scripts/export_stage1_encoder.sh

export IMAGE_DIR=/path/to/he_tiles
export EMBEDDING_DIR=/path/to/embeddings/staware
bash scripts/extract_staware_embeddings.sh
```

For the raw-CONCH control, create embeddings without the Stage 1 checkpoint:

```bash
export IMAGE_DIR=/path/to/he_tiles
export EMBEDDING_DIR=/path/to/embeddings/raw_conch
bash scripts/extract_conch_embeddings.sh
```

Both extractors save a 512-dimensional float32 vector per image, named by image stem. Preserve the same source images and filenames when preparing training, validation, and inference embeddings. CONCH model access is also required for raw-CONCH extraction.

## Stage 2 image layout

BCI training uses paired trainA (H&E) and trainB (IHC) directories. The prepared MIST layout uses trainA, trainB, testA, and testB. Pair filenames must match. Conditioned training also expects embeddings whose image stems match H&E files.

The MIST image preparation helper resizes source trainA/trainB and valA/valB pairs to 512 square pixels:

```bash
python scripts/prepare_mist.py \
  --source_root /path/to/mist_source \
  --output_root /path/to/mist_her2_512
```

Set the base model path and data root before Stage 2 training:

```bash
export DATA_ROOT=/path/to/BCI/TrainValAB_512
export BASE_MODEL=/path/to/stable-diffusion-v1-5
```

BASE_MODEL may also name a compatible locally cached Diffusers model. The default sampling setup in the examples follows the archived 512-pixel, 100-epoch experiment settings. Adjust process and GPU counts to match available hardware.

Train the H&E-only baseline, raw CONCH, ST-aware SpaIHC, or shuffled-conditioning control:

```bash
bash scripts/train_bci.sh baseline 42
bash scripts/train_bci.sh raw_conch 42
bash scripts/train_bci.sh staware_ours 42
bash scripts/train_bci.sh shuffled_staware 42
```

For MIST, point DATA_ROOT to the prepared MIST root and run:

```bash
export DATA_ROOT=/path/to/mist_her2_512
bash scripts/train_mist.sh baseline 42
bash scripts/train_mist.sh raw_conch 42
bash scripts/train_mist.sh staware_ours 42
bash scripts/train_mist.sh shuffled_staware 42
```

The seeded wrappers accept environment overrides for NPROC, CUDA_VISIBLE_DEVICES, TRAIN_BS, EPOCHS, NUM_SAMPLES_TO_USE, and OUT_ROOT. scripts/train_bci_formal.sh is the historical four-GPU BCI protocol wrapper and accepts its archived seeds and GPU list. Use the seeded wrappers for hardware configurations outside that formal setup.

See INFERENCE.md and EVALUATION.md for held-out generation and metrics.
