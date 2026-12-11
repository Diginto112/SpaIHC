from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from anndata import AnnData


@dataclass
class NormalizedOmics:
    adata: AnnData
    matrix: np.ndarray
    genes: List[str]


def _as_dense_float32(x) -> np.ndarray:
    if hasattr(x, "toarray"):
        x = x.toarray()
    return np.asarray(x, dtype=np.float32)


def _safe_upper_unique_adata(adata: "AnnData") -> "AnnData":
    adata = adata.copy()
    adata.var_names = adata.var_names.astype(str).str.upper()
    adata = adata[:, ~adata.var_names.duplicated()].copy()
    keep = ~adata.var_names.str.contains("BLANK|CONTROL|AMBIGUOUS", case=False, regex=True)
    adata = adata[:, keep].copy()
    return adata


def _smooth_visium(adata: "AnnData", x: np.ndarray, st_technology: str | None) -> np.ndarray:
    from sklearn.neighbors import NearestNeighbors
    if st_technology not in {"Visium", "Visium HD"}:
        return x
    if not {"array_row", "array_col"}.issubset(set(adata.obs.columns)):
        return x
    coords = adata.obs[["array_row", "array_col"]].to_numpy()
    if len(coords) <= 1 or not np.isfinite(coords).all():
        return x
    graph = NearestNeighbors(radius=np.sqrt(2), algorithm="kd_tree").fit(coords).radius_neighbors_graph(
        coords, mode="connectivity"
    )
    counts = np.asarray(graph.sum(axis=1)).ravel()
    counts[counts == 0] = 1
    return (0.5 * (graph.dot(x) / counts[:, None]) + 0.5 * x).astype(np.float32)


def normalize_hest_adata(
    sample,
    gene_norm: str = "log_norm",
    spot_context: bool = True,
    min_gene_counts: int = 3,
    min_cell_counts: int = 1,
) -> NormalizedOmics:
    """Normalize one HEST sample while keeping all filtered genes.

    The returned AnnData keeps obs_names/barcodes aligned with matrix rows.
    """
    import scanpy as sc
    from anndata import AnnData
    from scipy.sparse import csr_matrix

    st_technology = sample.meta.get("st_technology") if hasattr(sample, "meta") else None
    adata = _safe_upper_unique_adata(sample.adata)

    x_raw = _as_dense_float32(adata.X)
    x_smooth = _smooth_visium(adata, x_raw, st_technology)
    adata.layers["X_smooth"] = csr_matrix(x_smooth)

    sc.pp.filter_genes(adata, min_counts=min_gene_counts)
    sc.pp.filter_cells(adata, min_counts=min_cell_counts)

    if gene_norm == "log_norm":
        sc.pp.normalize_total(adata, target_sum=1e4, inplace=True)
        sc.pp.log1p(adata)
        # Recreate smoothed layer after gene/cell filtering in matching shape.
        x_after = _as_dense_float32(adata.layers["X_smooth"])
        smooth_adata = AnnData(X=x_after, obs=adata.obs.copy(), var=adata.var.copy())
        sc.pp.normalize_total(smooth_adata, target_sum=1e4, inplace=True)
        sc.pp.log1p(smooth_adata)
        adata.layers["X_smooth"] = csr_matrix(_as_dense_float32(smooth_adata.X))

    x_matrix = _as_dense_float32(adata.layers["X_smooth"] if spot_context else adata.X)
    return NormalizedOmics(adata=adata, matrix=x_matrix, genes=list(map(str, adata.var_names)))


def build_global_gene_panel(
    normalized_samples: Sequence[NormalizedOmics],
    n_train_genes: int,
    forced_genes: Iterable[str] | None = None,
    criterion: str = "hvg",
) -> Tuple[List[str], List[str]]:
    """Build one shared gene panel across samples.

    forced_genes are inserted first when available in all included samples. The rest is
    filled by high-variance or high-expression genes computed across the shared gene set.
    """
    if len(normalized_samples) == 0:
        raise ValueError("No normalized samples provided")

    gene_sets = [set(s.genes) for s in normalized_samples]
    common = set.intersection(*gene_sets)
    if not common:
        raise ValueError("No common genes across samples after filtering")

    forced = []
    missing_forced = []
    for g in forced_genes or []:
        gu = str(g).upper()
        if gu in common and gu not in forced:
            forced.append(gu)
        elif gu not in common:
            missing_forced.append(gu)

    common_list = sorted(common)
    gene_to_global = {g: i for i, g in enumerate(common_list)}

    # Accumulate mean and second moment without keeping all samples concatenated.
    count = 0
    sums = np.zeros(len(common_list), dtype=np.float64)
    sq_sums = np.zeros(len(common_list), dtype=np.float64)
    for sample in normalized_samples:
        idx = [sample.genes.index(g) for g in common_list]
        x = sample.matrix[:, idx].astype(np.float64, copy=False)
        sums += x.sum(axis=0)
        sq_sums += np.square(x).sum(axis=0)
        count += x.shape[0]

    means = sums / max(count, 1)
    variances = sq_sums / max(count, 1) - np.square(means)
    variances = np.maximum(variances, 0.0)

    if criterion == "heg":
        scores = means
    else:
        scores = variances

    order = np.argsort(-scores)
    panel = list(forced)
    forced_set = set(panel)
    for idx in order:
        g = common_list[int(idx)]
        if g in forced_set:
            continue
        panel.append(g)
        if len(panel) >= int(n_train_genes):
            break

    if len(panel) < int(n_train_genes):
        raise ValueError(f"Only {len(panel)} shared genes available, requested {n_train_genes}")

    return panel[: int(n_train_genes)], missing_forced


def matrix_for_panel(normalized: NormalizedOmics, gene_panel: Sequence[str]) -> np.ndarray:
    gene_to_idx = {g: i for i, g in enumerate(normalized.genes)}
    missing = [g for g in gene_panel if g not in gene_to_idx]
    if missing:
        raise ValueError(f"Sample is missing genes from panel: {missing[:10]}")
    idx = [gene_to_idx[g] for g in gene_panel]
    return normalized.matrix[:, idx].astype(np.float32, copy=False)
