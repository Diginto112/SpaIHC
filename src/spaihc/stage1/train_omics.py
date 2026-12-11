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

from spaihc.stage1.common import (
    AverageMeter,
    batch_pearson,
    compute_gene_stats_from_manifest,
    load_yaml,
    per_process_batch_size,
    save_yaml,
    seed_everything,
    unwrap_model,
)


def build_gene_model(cfg, num_genes: int):
    mixin = ModelMixin()
    mixin.conf = cfg
    return mixin.get_gene_model(num_genes=num_genes)


def run_epoch(accelerator, model, loader, loss_fn, optimizer=None, scheduler=None, cfg=None, desc="train"):
    train = optimizer is not None
    model.train(train)
    loss_meter = AverageMeter()
    pcc_meter = AverageMeter()
    pbar = tqdm(loader, disable=not accelerator.is_local_main_process, desc=desc)

    for _, gene_dict, _ in pbar:
        x_gene = gene_dict["X"].to(accelerator.device, non_blocking=True)
        with torch.set_grad_enabled(train):
            ret = model(x_gene)
            y_gene = ret["y"] if isinstance(ret, dict) else ret
            loss = loss_fn(y_gene, x_gene)
            loss_model = accelerator.unwrap_model(model)
            if isinstance(ret, dict) and hasattr(loss_model, "compute_loss"):
                z = ret.get("z", y_gene)
                beta = (1.0 / max(1, int(z.shape[-1]))) if bool(cfg.get("kl_loss", False)) else 0.0
                aux = loss_model.compute_loss(ret, x_gene, beta=beta)
                loss = loss + sum(v.to(loss.device) for v in aux.values())

            if train:
                accelerator.backward(loss)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if scheduler is not None:
                    scheduler.step()

        batch_n = int(x_gene.shape[0])
        gathered_loss = accelerator.gather_for_metrics(loss.detach().float()).mean().item()
        pcc = batch_pearson(y_gene.detach(), x_gene.detach()).item()
        gathered_pcc = accelerator.gather_for_metrics(torch.tensor(pcc, device=accelerator.device)).mean().item()
        loss_meter.update(gathered_loss, batch_n)
        pcc_meter.update(gathered_pcc, batch_n)
        pbar.set_postfix(loss=f"{loss_meter.avg:.4f}", pcc=f"{pcc_meter.avg:.4f}")

    return {"loss": loss_meter.avg, "pcc": pcc_meter.avg}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Stage 1 spatial-omics encoder.")
    parser.add_argument("--config", required=True, help="Path to the Stage 1 encoder configuration.")
    parser.add_argument("--data-root", "--data_root", dest="data_root", required=True)
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", required=True)
    parser.add_argument("--train-manifest", "--train_manifest", dest="train_manifest", default="manifest_train.csv")
    parser.add_argument("--val-manifest", "--val_manifest", dest="val_manifest", default="manifest_val.csv")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--num-workers", "--num_workers", dest="num_workers", type=int, default=None)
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
    accelerator.wait_for_everyone()

    train_csv = Path(args.train_manifest)
    if not train_csv.is_absolute():
        train_csv = data_root / train_csv
    val_csv = Path(args.val_manifest)
    if not val_csv.is_absolute():
        val_csv = data_root / val_csv
    train_ds = HestSpotDataset(train_csv, load_images=False, dummy_img_size=int(cfg.get("img_size", 224)))
    val_ds = HestSpotDataset(val_csv, load_images=False, dummy_img_size=int(cfg.get("img_size", 224))) if val_csv.exists() and len(pd.read_csv(val_csv)) > 0 else None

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

    gene_panel = json.loads((data_root / "gene_panel.json").read_text())
    model = build_gene_model(cfg, num_genes=len(gene_panel))

    gene_stats = None
    if cfg.get("gene_loss") in {"standardized_mse", "barlow_std_mse"}:
        mean, std = compute_gene_stats_from_manifest(train_csv)
        gene_stats = pd.DataFrame({"mean": mean, "std": std})
        if accelerator.is_main_process:
            pd.DataFrame({"gene": gene_panel, "mean": mean, "std": std}).to_csv(output_dir / "gene_stats.csv", index=False)

    loss_fn, _ = get_gene_loss_fn(method=cfg.get("gene_loss", "barlow_std_mse"), world_size=1, gene_stats=gene_stats)
    optimizer = AdamW(model.parameters(), lr=float(cfg.get("warmup_lr", cfg.get("gene_lr", 5e-4))), weight_decay=float(cfg.get("weight_decay", 0.0)))
    epochs = int(args.epochs or cfg.get("omics_epochs", 3))
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, epochs * len(train_loader)))

    if val_loader is not None:
        model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(model, optimizer, train_loader, val_loader, scheduler)
    else:
        model, optimizer, train_loader, scheduler = accelerator.prepare(model, optimizer, train_loader, scheduler)

    best_val = float("inf")
    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(accelerator, model, train_loader, loss_fn, optimizer, scheduler, cfg, desc=f"omics train {epoch}/{epochs}")
        val_metrics = None
        if val_loader is not None:
            with torch.no_grad():
                val_metrics = run_epoch(accelerator, model, val_loader, loss_fn, optimizer=None, scheduler=None, cfg=cfg, desc=f"omics val {epoch}/{epochs}")
        score = val_metrics["loss"] if val_metrics else train_metrics["loss"]
        if accelerator.is_main_process:
            print({"epoch": epoch, "train": train_metrics, "val": val_metrics})
            ckpt = {
                "state_dict": unwrap_model(accelerator, model).state_dict(),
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
        print(f"Omics training complete. best_loss={best_val:.6f} output_dir={output_dir}")


if __name__ == "__main__":
    main()
