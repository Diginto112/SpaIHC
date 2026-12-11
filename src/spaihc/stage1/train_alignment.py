from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from accelerate import Accelerator
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm.auto import tqdm

from spaihc.stage1.data.hest_spot_dataset import HestSpotDataset
from spaihc.stage1.losses.gene_loss import get_gene_loss_fn
from spaihc.stage1.models.load_model import ModelMixin
from spaihc.stage1.utils.constants import EMB_DICT

from spaihc.stage1.common import (
    AverageMeter,
    batch_pearson,
    compute_gene_stats_from_manifest,
    load_organ_ids,
    load_yaml,
    per_process_batch_size,
    save_yaml,
    seed_everything,
    symmetric_clip_loss,
    unwrap_model,
)


def build_models(cfg, gene_panel, omics_checkpoint, hf_token=None, organ_ids=None):
    mixin = ModelMixin()
    mixin.conf = cfg
    mixin.emb_dict = EMB_DICT
    mixin.organ_ids = organ_ids or {"Unknown": 0}
    gene_model = mixin.get_gene_model(num_genes=len(gene_panel))
    ckpt = torch.load(omics_checkpoint, map_location="cpu")
    state = ckpt.get("state_dict", ckpt)
    state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = gene_model.load_state_dict(state, strict=False)
    if missing:
        print(f"Warning: gene_model missing keys: {missing[:10]}")
    if unexpected:
        print(f"Warning: gene_model unexpected keys: {unexpected[:10]}")

    img_model, img_transform, img_precision = mixin.get_img_model(
        cfg.get("encoder", "conch"),
        partial_blocks=int(cfg.get("partial_blocks", 1)),
        use_adapter=bool(cfg.get("use_adapter", False)),
        adapter_bottleneck=int(cfg.get("adapter_bottleneck", 256)),
        hf_token=hf_token,
    )
    return img_model, img_transform, img_precision, gene_model


def set_trainable_gene_branch(gene_model, train_gene_branch: bool):
    for p in gene_model.parameters():
        p.requires_grad = bool(train_gene_branch)
    gene_model.train(bool(train_gene_branch))


def run_epoch(
    accelerator,
    img_model,
    gene_model,
    loader,
    gene_loss_fn,
    optimizer=None,
    scheduler=None,
    cfg=None,
    img_precision=torch.float32,
    train_gene_branch=False,
    desc="train",
):
    train = optimizer is not None
    img_model.train(train)
    gene_model.train(train and train_gene_branch)
    loss_meter = AverageMeter()
    contrast_meter = AverageMeter()
    recon_meter = AverageMeter()
    pcc_meter = AverageMeter()
    cos_meter = AverageMeter()

    pbar = tqdm(loader, disable=not accelerator.is_local_main_process, desc=desc)
    for x_img, gene_dict, meta in pbar:
        x_img = x_img.to(accelerator.device, dtype=img_precision, non_blocking=True)
        x_gene = gene_dict["X"].to(accelerator.device, non_blocking=True)
        organ_id = None
        if isinstance(meta, dict) and "organ_id" in meta:
            organ_id = meta["organ_id"].to(accelerator.device) if torch.is_tensor(meta["organ_id"]) else None

        with torch.set_grad_enabled(train):
            if train_gene_branch:
                gene_ret = gene_model(x_gene)
            else:
                with torch.no_grad():
                    gene_ret = gene_model(x_gene)
            z_gene = gene_ret["z"] if isinstance(gene_ret, dict) else gene_ret

            z_img, y_img = img_model(x_img, decode=True, organ_id=organ_id)
            contrast = symmetric_clip_loss(
                z_img,
                z_gene.detach() if not train_gene_branch else z_gene,
                temperature=float(cfg.get("temperature", 0.05)),
                l2_norm=bool(cfg.get("l2_norm", True)),
            )
            recon_img = gene_loss_fn(y_img.float(), x_gene.float())
            loss = float(cfg.get("lambda_contrast", 1.0)) * contrast + float(cfg.get("lambda_recon_img", 1.0)) * recon_img

            if train_gene_branch and float(cfg.get("lambda_recon_gene", 0.0)) > 0 and isinstance(gene_ret, dict) and "y" in gene_ret:
                recon_gene = gene_loss_fn(gene_ret["y"].float(), x_gene.float())
                loss = loss + float(cfg.get("lambda_recon_gene", 0.0)) * recon_gene

            if train:
                accelerator.backward(loss)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()

        with torch.no_grad():
            cos = torch.nn.functional.cosine_similarity(z_img.float(), z_gene.float(), dim=-1).mean()
            pcc = batch_pearson(y_img.float(), x_gene.float())

        batch_n = int(x_gene.shape[0])
        loss_meter.update(accelerator.gather_for_metrics(loss.detach().float()).mean().item(), batch_n)
        contrast_meter.update(accelerator.gather_for_metrics(contrast.detach().float()).mean().item(), batch_n)
        recon_meter.update(accelerator.gather_for_metrics(recon_img.detach().float()).mean().item(), batch_n)
        pcc_meter.update(accelerator.gather_for_metrics(pcc.detach().float()).mean().item(), batch_n)
        cos_meter.update(accelerator.gather_for_metrics(cos.detach().float()).mean().item(), batch_n)
        pbar.set_postfix(
            loss=f"{loss_meter.avg:.4f}",
            clip=f"{contrast_meter.avg:.4f}",
            recon=f"{recon_meter.avg:.4f}",
            pcc=f"{pcc_meter.avg:.4f}",
            cos=f"{cos_meter.avg:.4f}",
        )

    return {
        "loss": loss_meter.avg,
        "contrast": contrast_meter.avg,
        "recon_img": recon_meter.avg,
        "pcc": pcc_meter.avg,
        "cosine": cos_meter.avg,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Stage 1 H&E–ST alignment model.")
    parser.add_argument("--config", required=True, help="Path to the Stage 1 encoder configuration.")
    parser.add_argument("--data-root", "--data_root", dest="data_root", required=True)
    parser.add_argument("--omics-checkpoint", "--omics_ckpt", dest="omics_checkpoint", required=True)
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", required=True)
    parser.add_argument("--train-manifest", "--train_manifest", dest="train_manifest", default="manifest_train.csv")
    parser.add_argument("--val-manifest", "--val_manifest", dest="val_manifest", default="manifest_val.csv")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--num-workers", "--num_workers", dest="num_workers", type=int, default=None)
    parser.add_argument("--hf-token", "--hf_token", dest="hf_token", default=None)
    parser.add_argument("--train-gene-branch", "--train_gene_branch", dest="train_gene_branch", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    seed_everything(int(cfg.get("seed", 42)))
    accelerator = Accelerator(gradient_accumulation_steps=int(cfg.get("grad_accum", 1)))

    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
        save_yaml(cfg, output_dir / "config.yaml")
        if (data_root / "gene_panel.json").exists():
            (output_dir / "gene_panel.json").write_text((data_root / "gene_panel.json").read_text())
        if (data_root / "organ_ids.json").exists():
            (output_dir / "organ_ids.json").write_text((data_root / "organ_ids.json").read_text())
    accelerator.wait_for_everyone()

    gene_panel = json.loads((data_root / "gene_panel.json").read_text())
    img_model, img_transform, img_precision, gene_model = build_models(
        cfg,
        gene_panel,
        args.omics_checkpoint,
        hf_token=args.hf_token,
        organ_ids=load_organ_ids(data_root),
    )
    set_trainable_gene_branch(gene_model, args.train_gene_branch)

    train_csv = Path(args.train_manifest)
    if not train_csv.is_absolute():
        train_csv = data_root / train_csv
    val_csv = Path(args.val_manifest)
    if not val_csv.is_absolute():
        val_csv = data_root / val_csv
    train_ds = HestSpotDataset(train_csv, img_transform=img_transform, load_images=True, dummy_img_size=int(cfg.get("img_size", 224)))
    val_ds = HestSpotDataset(val_csv, img_transform=img_transform, load_images=True, dummy_img_size=int(cfg.get("img_size", 224))) if val_csv.exists() and len(pd.read_csv(val_csv)) > 0 else None

    local_bs = per_process_batch_size(int(cfg.get("batch_size", 384)), accelerator.num_processes)
    num_workers = args.num_workers if args.num_workers is not None else int(cfg.get("workers", 4))
    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=local_bs,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=num_workers > 0,
    )
    val_loader = None
    if val_ds is not None:
        val_loader = torch.utils.data.DataLoader(
            val_ds,
            batch_size=local_bs,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=False,
            persistent_workers=num_workers > 0,
        )

    gene_stats = None
    if cfg.get("gene_loss") in {"standardized_mse", "barlow_std_mse"}:
        mean, std = compute_gene_stats_from_manifest(train_csv)
        gene_stats = pd.DataFrame({"mean": mean, "std": std})
    gene_loss_fn, _ = get_gene_loss_fn(method=cfg.get("gene_loss", "barlow_std_mse"), world_size=1, gene_stats=gene_stats)

    params = [p for p in img_model.parameters() if p.requires_grad]
    if args.train_gene_branch:
        params += [p for p in gene_model.parameters() if p.requires_grad]
    if len(params) == 0:
        raise RuntimeError("No trainable parameters. Check LoRA/adapter/partial_blocks settings.")
    optimizer = AdamW(params, lr=float(cfg.get("img_lr", 1e-4)), weight_decay=float(cfg.get("weight_decay", 0.2)))
    epochs = int(args.epochs or cfg.get("alignment_epochs", 10))
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, epochs * len(train_loader)))

    if val_loader is not None:
        img_model, gene_model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
            img_model, gene_model, optimizer, train_loader, val_loader, scheduler
        )
    else:
        img_model, gene_model, optimizer, train_loader, scheduler = accelerator.prepare(
            img_model, gene_model, optimizer, train_loader, scheduler
        )

    best_val = float("inf")
    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(
            accelerator,
            img_model,
            gene_model,
            train_loader,
            gene_loss_fn,
            optimizer=optimizer,
            scheduler=scheduler,
            cfg=cfg,
            img_precision=img_precision,
            train_gene_branch=args.train_gene_branch,
            desc=f"alignment train {epoch}/{epochs}",
        )
        val_metrics = None
        if val_loader is not None:
            with torch.no_grad():
                val_metrics = run_epoch(
                    accelerator,
                    img_model,
                    gene_model,
                    val_loader,
                    gene_loss_fn,
                    optimizer=None,
                    scheduler=None,
                    cfg=cfg,
                    img_precision=img_precision,
                    train_gene_branch=args.train_gene_branch,
                    desc=f"alignment val {epoch}/{epochs}",
                )
        score = val_metrics["loss"] if val_metrics else train_metrics["loss"]
        if accelerator.is_main_process:
            print({"epoch": epoch, "train": train_metrics, "val": val_metrics})
            ckpt = {
                "vision_state_dict": unwrap_model(accelerator, img_model).state_dict(),
                "gene_state_dict": unwrap_model(accelerator, gene_model).state_dict(),
                "config": cfg,
                "epoch": epoch,
                "gene_panel": gene_panel,
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
            }
            torch.save(ckpt, output_dir / "last.pt")
            if score < best_val:
                best_val = score
                torch.save(ckpt, output_dir / "best.pt")
        accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        print(f"Alignment training complete. best_loss={best_val:.6f} output_dir={output_dir}")


if __name__ == "__main__":
    main()
