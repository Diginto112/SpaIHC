import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    for key in ("projection_head", "gene_model"):
        if str(config.get(key, "")).lower() in {"none", "null"}:
            config[key] = None if key == "gene_model" else "none"

    if "omics_epochs" not in config:
        config["omics_epochs"] = config.get("stage1_epochs", config.get("warmup_epochs"))
    if "alignment_epochs" not in config:
        config["alignment_epochs"] = config.get("stage2_epochs", config.get("epochs"))
    return config


def save_yaml(config: dict[str, Any], path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def per_process_batch_size(global_batch_size: int, num_processes: int) -> int:
    return max(1, math.ceil(int(global_batch_size) / max(1, int(num_processes))))


def load_organ_ids(data_root: str | Path | None = None) -> dict[str, int]:
    """Load organ IDs from a dataset/export directory, falling back to Unknown."""
    if data_root is None:
        return {"Unknown": 0}

    path = Path(data_root) / "organ_ids.json"
    if not path.is_file():
        return {"Unknown": 0}
    organ_ids = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(organ_ids, dict):
        raise ValueError(f"Expected an organ-name mapping in {path}")
    return {str(name): int(index) for name, index in organ_ids.items()}


def compute_gene_stats_from_manifest(manifest_csv: str | Path) -> tuple[np.ndarray, np.ndarray]:
    frame = pd_read_manifest(manifest_csv)
    sums = None
    squared_sums = None
    count = 0

    for gene_path, rows in frame.groupby("gene_npy"):
        genes = np.load(gene_path, mmap_mode="r")
        indices = rows["gene_index"].to_numpy(dtype=np.int64)
        values = np.asarray(genes[indices], dtype=np.float64)
        values_sum = values.sum(axis=0)
        values_squared_sum = np.square(values).sum(axis=0)
        sums = values_sum if sums is None else sums + values_sum
        squared_sums = values_squared_sum if squared_sums is None else squared_sums + values_squared_sum
        count += values.shape[0]

    if sums is None or count == 0:
        raise ValueError(f"No rows available to compute gene statistics: {manifest_csv}")

    mean = sums / count
    variance = np.maximum(squared_sums / count - np.square(mean), 0.0)
    standard_deviation = np.sqrt(variance)
    standard_deviation[standard_deviation == 0] = 1.0
    return mean.astype(np.float32), standard_deviation.astype(np.float32)


def pd_read_manifest(manifest_csv: str | Path):
    import pandas as pd

    path = Path(manifest_csv).resolve()
    frame = pd.read_csv(path)
    for column in ("patch_h5", "gene_npy"):
        if column not in frame:
            continue
        resolved_paths = []
        for value in frame[column]:
            item_path = Path(str(value)).expanduser()
            if not item_path.is_absolute():
                item_path = path.parent / item_path
            resolved_paths.append(str(item_path.resolve()))
        frame[column] = resolved_paths
    return frame


class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.total = 0.0
        self.count = 0

    def update(self, value: float, count: int = 1) -> None:
        self.total += float(value) * int(count)
        self.count += int(count)

    @property
    def avg(self) -> float:
        return self.total / max(1, self.count)


def batch_pearson(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prediction = prediction.float() - prediction.float().mean(dim=-1, keepdim=True)
    target = target.float() - target.float().mean(dim=-1, keepdim=True)
    numerator = (prediction * target).sum(dim=-1)
    denominator = torch.sqrt(
        (prediction.square().sum(dim=-1) * target.square().sum(dim=-1)).clamp_min(1e-12)
    )
    return (numerator / denominator).mean()


def symmetric_clip_loss(
    image_embedding: torch.Tensor,
    gene_embedding: torch.Tensor,
    temperature: float = 0.05,
    l2_norm: bool = True,
) -> torch.Tensor:
    if l2_norm:
        image_embedding = torch.nn.functional.normalize(image_embedding.float(), dim=-1)
        gene_embedding = torch.nn.functional.normalize(gene_embedding.float(), dim=-1)
    logits = image_embedding @ gene_embedding.t() / float(temperature)
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (
        torch.nn.functional.cross_entropy(logits, labels)
        + torch.nn.functional.cross_entropy(logits.t(), labels)
    )


def unwrap_model(accelerator, model):
    return accelerator.unwrap_model(model) if accelerator is not None else model
