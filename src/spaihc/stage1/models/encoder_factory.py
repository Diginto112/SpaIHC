"""CONCH image backbone factory used by the SpaIHC alignment model."""

from __future__ import annotations

import os
import traceback
from typing import Optional

import torch
from torchvision import transforms


class ConchInferenceEncoder(torch.nn.Module):
    def __init__(self, hf_token: Optional[str] = None) -> None:
        super().__init__()
        try:
            from conch.open_clip_custom import create_model_from_pretrained
        except ImportError as error:
            raise ImportError(
                "CONCH is required. Install it from https://github.com/Mahmoodlab/CONCH."
            ) from error

        try:
            self.model, self.eval_transforms = create_model_from_pretrained(
                "conch_ViT-B-16",
                "hf_hub:MahmoodLab/CONCH",
                hf_auth_token=hf_token,
            )
        except TypeError:
            if hf_token:
                os.environ["HF_TOKEN"] = hf_token
            self.model, self.eval_transforms = create_model_from_pretrained(
                "conch_ViT-B-16", "hf_hub:MahmoodLab/CONCH"
            )
        except Exception as error:
            traceback.print_exc()
            raise RuntimeError(
                "Could not load CONCH. Verify model access and the Hugging Face token."
            ) from error
        self.precision = torch.float32


def encoder_factory(name: str, **kwargs) -> ConchInferenceEncoder:
    if name != "conch":
        raise ValueError(
            f"SpaIHC Stage 1 currently supports the CONCH backbone, received {name!r}."
        )
    return ConchInferenceEncoder(hf_token=kwargs.get("hf_token"))
