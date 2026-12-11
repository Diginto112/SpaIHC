"""Model components for the SpaIHC ST-aware representation pipeline."""

from __future__ import annotations

import re
from typing import Any

import torch
from torch import nn
from torchvision.transforms import Compose

from spaihc.stage1.models.adapter import VisionAdapter
from spaihc.stage1.models.components import create_mlp
from spaihc.stage1.models.encoder_factory import encoder_factory
from spaihc.stage1.models.gene_model import GeneVAE
from spaihc.stage1.utils.constants import EMB_DICT


class ModelMixin:
    """Construct the gene and image models used by Stage 1 training."""

    def __init__(self) -> None:
        self.conf: dict[str, Any] = {}
        self.emb_dict = EMB_DICT
        self.organ_ids: dict[str, int] = {"Unknown": 0}

    def get_gene_model(self, num_genes: int) -> GeneVAE:
        if self.conf.get("gene_model") != "vae":
            raise ValueError("SpaIHC Stage 1 supports gene_model: vae.")
        return GeneVAE(
            in_dim=num_genes,
            latent_dim=int(self.conf.get("out_dim", 512)),
            hidden_dims=self.conf.get("hidden_dims", [1024, 512]),
            mask_ratio=float(self.conf.get("mask_ratio", 0.0)),
            dropout=float(self.conf.get("vae_dropout", 0.0)),
            projection_head=self.conf.get("projection_head"),
            dec_batch_norm=bool(self.conf.get("dec_batch_norm", False)),
            dec_dropout=float(self.conf.get("dec_dropout", 0.0)),
        )

    def get_img_model(
        self,
        encoder: str = "conch",
        partial_blocks: int = 0,
        use_adapter: bool = False,
        adapter_bottleneck: int = 256,
        hf_token: str | None = None,
    ):
        if encoder != "conch":
            raise ValueError("SpaIHC Stage 1 currently supports CONCH.")

        pretrained = encoder_factory("conch", hf_token=hf_token)
        model = pretrained.model.visual
        image_transform = Compose(pretrained.eval_transforms.transforms[2:])
        precision = pretrained.precision

        model.proj_contrast.requires_grad_(False)
        model.attn_pool_caption.requires_grad_(False)
        model.ln_caption.requires_grad_(False)
        model.forward = model.forward_no_head

        if self.conf.get("model") == "linprobe" and not use_adapter:
            for parameter in model.parameters():
                parameter.requires_grad = False
        elif partial_blocks > 0 and not use_adapter:
            self._unfreeze_conch_blocks(model, partial_blocks)
        elif use_adapter:
            model = VisionAdapter(
                model,
                bottleneck=adapter_bottleneck,
                dims=self.emb_dict[encoder],
            )

        if self.conf.get("use_lora", False) and self.conf.get("model") != "linprobe":
            model = self._wrap_lora(model, partial_blocks)

        organ_token = bool(self.conf.get("organ_token", False))
        image_decoder = float(self.conf.get("lambda_recon_img", 0.0)) > 0.0
        model = PatchRecEncoder(
            model,
            out_dim=int(self.conf.get("out_dim", 512)),
            rec_dim=int(self.conf.get("n_train_genes", 2000)),
            eval_transforms=image_transform,
            precision=precision,
            organ_token=organ_token,
            organ_ids=self.organ_ids,
            add_decoder=image_decoder,
            projection_head=self.conf.get("projection_head"),
            dec_batch_norm=bool(self.conf.get("dec_batch_norm", False)),
            dec_dropout=float(self.conf.get("dec_dropout", 0.0)),
            use_adapter=use_adapter,
            adapter_bottleneck=adapter_bottleneck,
        )
        return model, image_transform, precision

    def _wrap_lora(self, model: nn.Module, partial_blocks: int) -> nn.Module:
        from peft import LoraConfig, get_peft_model

        for parameter in model.parameters():
            parameter.requires_grad = False
        target_modules = self._conch_lora_targets(model, partial_blocks)
        lora_config = LoraConfig(target_modules=target_modules, task_type=None, **self.conf["lora"])
        print("Using LoRA with targets:", target_modules)
        wrapped_model = get_peft_model(model, lora_config)
        wrapped_model.print_trainable_parameters()
        return wrapped_model

    @staticmethod
    def _unfreeze_conch_blocks(model: nn.Module, partial_blocks: int) -> None:
        for parameter in model.parameters():
            parameter.requires_grad = False
        if partial_blocks >= 12:
            raise ValueError("partial_blocks must be smaller than 12 for CONCH.")
        trainable_prefixes = [
            *(f"trunk.blocks.{11 - index}" for index in range(partial_blocks)),
            "attn_pool_contrast",
            "ln_contrast",
            "head",
            "trunk.norm",
        ]
        for name, parameter in model.named_parameters():
            if any(prefix in name for prefix in trainable_prefixes):
                parameter.requires_grad = True

    @staticmethod
    def _conch_lora_targets(model: nn.Module, partial_blocks: int) -> list[str]:
        block_pattern = re.compile(r"trunk\.blocks\.(\d+)")
        block_numbers = [
            int(match.group(1))
            for name, _ in model.named_modules()
            if (match := block_pattern.search(name))
        ]
        maximum_block = max(block_numbers, default=-1)
        number_of_blocks = max(1, partial_blocks)
        minimum_block = maximum_block - number_of_blocks + 1
        supported_types = (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Embedding)
        targets = set()
        for name, module in model.named_modules():
            if not isinstance(module, supported_types):
                continue
            match = block_pattern.search(name)
            if match and int(match.group(1)) < minimum_block:
                continue
            if ("attn" in name or "mlp" in name) and not name.startswith(
                ("attn_pool_contrast", "attn_pool_caption")
            ):
                targets.add(name)
        return sorted(targets)


class PatchRecEncoder(nn.Module):
    """Vision encoder with the same named decoder used in existing checkpoints."""

    def __init__(
        self,
        encoder: nn.Module,
        out_dim: int,
        rec_dim: int,
        eval_transforms,
        precision,
        organ_token: bool = False,
        organ_ids: dict[str, int] | None = None,
        add_decoder: bool = True,
        projection_head: str | None = None,
        dec_batch_norm: bool = False,
        dec_dropout: float = 0.0,
        use_adapter: bool = False,
        adapter_bottleneck: int = 256,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.organ_token = organ_token
        self.use_adapter = use_adapter
        if use_adapter:
            self.adapter = self.encoder.adapter

        self.organ_ids = organ_ids or {"Unknown": 0}
        if organ_token:
            self.organ_emb = nn.Embedding(len(self.organ_ids), out_dim)

        if projection_head == "linear":
            self.projection_head = nn.Linear(out_dim, out_dim)
        elif projection_head == "mlp":
            self.projection_head = create_mlp(in_dim=out_dim, out_dim=out_dim, batch_norm=False)
        else:
            self.projection_head = None

        try:
            from peft import PeftModel

            self.is_lora = isinstance(self.encoder, PeftModel)
        except ImportError:
            self.is_lora = False
        self.decoder = (
            ImgEmbDecoder(out_dim, rec_dim, batch_norm=dec_batch_norm, dropout=dec_dropout)
            if add_decoder
            else None
        )
        self.eval_transforms = eval_transforms
        self.precision = precision

    def forward(
        self,
        image: torch.Tensor,
        decode: bool = False,
        organ_id=None,
        projection: bool = False,
    ):
        embedding = self.encoder(image)
        if self.organ_token and organ_id is not None:
            embedding = embedding + self.organ_emb(organ_id)
        if self.use_adapter:
            embedding = self.adapter(embedding)

        reconstruction = self.decoder(embedding) if decode and self.decoder is not None else None
        if projection and self.projection_head is not None:
            embedding = self.projection_head(embedding)
        if decode and self.decoder is not None:
            return embedding, reconstruction
        return embedding


class ImgEmbDecoder(nn.Module):
    """Map an image embedding to gene-expression reconstruction targets."""

    def __init__(
        self,
        out_dim: int,
        rec_dim: int,
        hid_dim: int = 512,
        batch_norm: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(out_dim, hid_dim)]
        if batch_norm:
            layers.append(nn.BatchNorm1d(hid_dim))
        layers.extend([nn.ReLU(), nn.Dropout(dropout), nn.Linear(hid_dim, rec_dim), nn.ReLU()])
        self.decoder = nn.Sequential(*layers)

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        return self.decoder(embedding)
