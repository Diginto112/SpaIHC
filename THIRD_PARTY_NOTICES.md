# Third-party notices

## SpaIHC code

SpaIHC source code is distributed under the Apache License 2.0 in the repository root. Separately licensed pretrained models and datasets retain their own terms.

## Hugging Face Diffusers training example

`src/spaihc/stage2/train.py` is adapted from the Hugging Face Diffusers v0.32.1 InstructPix2Pix training example. The file retains the upstream Apache-2.0 copyright and license header and identifies its SpaIHC modifications. The full Apache-2.0 text is in `LICENSE`.

- Upstream training example: https://github.com/huggingface/diffusers/blob/v0.32.1/examples/instruct_pix2pix/train_instruct_pix2pix.py
- InstructPix2Pix paper: https://arxiv.org/abs/2211.09800
- Diffusers v0.32.1 license: https://github.com/huggingface/diffusers/blob/v0.32.1/LICENSE

## Pretrained models

- **CONCH** is loaded by Stage 1 and by the raw-CONCH embedding extractor. The CONCH project states that its code and model are available under CC BY-NC-ND 4.0 for non-commercial academic research, with attribution. Model use requires individual access approval and acceptance of the model terms. Do not redistribute the checkpoint or derived model weights under those terms. SpaIHC does not include CONCH weights.
- **Stable Diffusion v1.5** is the example base model used by the Stage 2 training instructions. Its checkpoint is subject to CreativeML OpenRAIL-M, including the use restrictions in that license. Training scripts accept a local Diffusers-compatible base model, so the license of the selected checkpoint also applies. No model weights are included.
- **Phikon** is an optional validation model in the Stage 2 trainer. The BCI and MIST launchers disable it. If enabled, the Phikon checkpoint is governed by Owkin's separate non-commercial license. No Phikon weights are included.

## Datasets

Datasets and prepared images are not included in this repository. Obtain each dataset from its provider and follow the terms that apply to the data files.

- **HEST** documentation states that HEST-1k data and related resources are released under CC BY-NC-SA 4.0. Check the current dataset card and any sample-specific conditions before downloading or sharing data.
- **BCI** provides its image data for academic and non-academic non-commercial uses, including research, teaching, and scientific publications. These terms are stated on the dataset download page. The BSD-3-Clause license in the BCI source-code repository applies to that source code, not automatically to the image dataset.
- **MIST** is the Multi-IHC Stain Translation dataset introduced by Li et al. The authors' repository provides dataset download links and cites the dataset paper, but does not state a separate dataset license. Its repository licenses cover source code and bundled upstream code. They do not automatically grant rights to redistribute the image data. Obtain the images from the authors' source and follow the terms stated by the data provider.

## Official sources

- CONCH repository terms: https://github.com/mahmoodlab/CONCH#license-and-terms-of-use
- CONCH CC BY-NC-ND 4.0 license: https://github.com/mahmoodlab/CONCH/blob/main/LICENSE
- CONCH model access: https://huggingface.co/MahmoodLab/CONCH
- Stable Diffusion v1.5 model card: https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5
- CreativeML OpenRAIL-M license: https://huggingface.co/spaces/CompVis/stable-diffusion-license
- Phikon model card: https://huggingface.co/owkin/phikon
- Phikon non-commercial license: https://github.com/owkin/HistoSSLscaling/blob/main/LICENSE.txt
- HEST dataset and license details: https://github.com/mahmoodlab/HEST and https://huggingface.co/datasets/MahmoodLab/hest
- BCI dataset terms and download instructions: https://github.com/bupt-ai-cz/BCI/blob/main/download_dataset.md
- BCI source-code license: https://github.com/bupt-ai-cz/BCI/blob/main/LICENSE
- MIST dataset paper: https://arxiv.org/abs/2303.06193
- MIST author repository and dataset download links: https://github.com/lifangda01/AdaptiveSupervisedPatchNCE/blob/master/README.md
- MIST author repository source-code licenses: https://github.com/lifangda01/AdaptiveSupervisedPatchNCE/blob/master/LICENSE
