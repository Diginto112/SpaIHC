from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
import h5py
import numpy as np
from PIL import Image


class HestSpotDataset(Dataset):
    """Read image patches and expression vectors listed in a HEST manifest."""

    def __init__(
        self,
        manifest_csv: str | Path,
        img_transform=None,
        load_images: bool = True,
        dummy_img_size: int = 224,
    ) -> None:
        self.manifest_csv = Path(manifest_csv).resolve()
        self.df = pd.read_csv(self.manifest_csv)
        if self.df.empty:
            raise ValueError(f"Manifest is empty: {self.manifest_csv}")

        required_columns = {"patch_h5", "patch_index", "gene_npy", "gene_index"}
        missing_columns = required_columns.difference(self.df.columns)
        if missing_columns:
            raise ValueError(f"Manifest missing columns: {sorted(missing_columns)}")

        for column in ("patch_h5", "gene_npy"):
            self.df[column] = self.df[column].map(self._resolve_path)

        self.img_transform = img_transform
        self.load_images = load_images
        self.dummy_img_size = int(dummy_img_size)
        self._h5_handles: dict[str, h5py.File] = {}
        self._gene_arrays: dict[str, np.ndarray] = {}

    def _resolve_path(self, value: str) -> str:
        path = Path(str(value)).expanduser()
        if not path.is_absolute():
            path = self.manifest_csv.parent / path
        return str(path.resolve())

    def __len__(self) -> int:
        return len(self.df)

    def close(self) -> None:
        for handle in self._h5_handles.values():
            try:
                handle.close()
            except Exception:
                pass
        self._h5_handles.clear()
        self._gene_arrays.clear()

    def __del__(self) -> None:
        self.close()

    def _get_h5(self, path: str) -> h5py.File:
        if path not in self._h5_handles:
            self._h5_handles[path] = h5py.File(path, "r")
        return self._h5_handles[path]

    def _get_gene_array(self, path: str) -> np.ndarray:
        if path not in self._gene_arrays:
            self._gene_arrays[path] = np.load(path, mmap_mode="r")
        return self._gene_arrays[path]

    def _read_image(self, row: pd.Series) -> torch.Tensor:
        if not self.load_images:
            return torch.zeros(3, self.dummy_img_size, self.dummy_img_size)

        h5_path = str(row["patch_h5"])
        h5_file = self._get_h5(h5_path)
        patch_key = next(
            (key for key in ("img", "imgs", "images", "patches") if key in h5_file),
            None,
        )
        if patch_key is None:
            raise KeyError(
                f"No image dataset found in {h5_path}. Available keys: {list(h5_file.keys())}"
            )

        image = h5_file[patch_key][int(row["patch_index"])]
        if image.ndim == 2:
            image = np.repeat(image[..., None], 3, axis=-1)
        if image.shape[-1] == 4:
            image = image[..., :3]

        image = Image.fromarray(image.astype(np.uint8))
        if self.img_transform is not None:
            return self.img_transform(image)

        pixels = np.asarray(image, dtype=np.float32) / 255.0
        return torch.from_numpy(pixels).permute(2, 0, 1).contiguous()

    def __getitem__(self, index: int):
        row = self.df.iloc[int(index)]
        image = self._read_image(row)
        genes = self._get_gene_array(str(row["gene_npy"]))
        expression = torch.from_numpy(
            np.asarray(genes[int(row["gene_index"])], dtype=np.float32).copy()
        )

        metadata = {
            "sample_id": row.get("sample_id", ""),
            "barcode": row.get("barcode", ""),
            "organ": row.get("organ", "Unknown"),
            "split": row.get("split", ""),
        }
        if "organ_id" in row:
            metadata["organ_id"] = int(row["organ_id"])
        if "x" in row and "y" in row:
            metadata["coords"] = torch.tensor(
                [float(row["x"]), float(row["y"])], dtype=torch.float32
            )
        return image, {"X": expression}, metadata


def make_hest_dataloader(
    manifest_csv: str | Path,
    img_transform=None,
    batch_size: int = 32,
    num_workers: int = 4,
    shuffle: bool = True,
    load_images: bool = True,
    dummy_img_size: int = 224,
    pin_memory: bool = True,
    drop_last: bool = False,
) -> DataLoader:
    """Construct a DataLoader for a HEST spot manifest."""
    dataset = HestSpotDataset(
        manifest_csv=manifest_csv,
        img_transform=img_transform,
        load_images=load_images,
        dummy_img_size=dummy_img_size,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        persistent_workers=num_workers > 0,
    )
