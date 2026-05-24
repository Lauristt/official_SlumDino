from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.io import read_image

from .paths import MASK_COLUMNS, load_dataset_frame


class TileDataset(Dataset):
    """Dataset for tiled satellite images and optional binary masks."""

    def __init__(
        self,
        csv_path: str | Path,
        norm_file: str | Path,
        project_root: str | Path,
        limit: str | int | None = None,
        selection: str = "all",
        seed: int = 42,
    ) -> None:
        self.df = load_dataset_frame(
            csv_path=csv_path,
            project_root=project_root,
            limit=limit,
            selection=selection,
            seed=seed,
        )
        if "x_location" not in self.df.columns:
            raise ValueError("CSV must contain column 'x_location'.")

        with open(norm_file, "r", encoding="utf-8") as f:
            norm_stats = json.load(f)

        self.normalize = transforms.Normalize(mean=norm_stats["mean"], std=norm_stats["std"])

    def __len__(self) -> int:
        return len(self.df)

    def _find_mask_path(self, row: pd.Series) -> Optional[str]:
        for col in MASK_COLUMNS:
            if col in row.index and pd.notna(row[col]) and str(row[col]).strip():
                return str(row[col])
        return None

    def __getitem__(self, idx: int) -> dict[str, object]:
        row = self.df.iloc[idx]
        image_path = str(row["x_location"])
        mask_path = self._find_mask_path(row)

        image_uint8 = read_image(image_path)
        if image_uint8.shape[0] == 4:
            image_uint8 = image_uint8[:3]
        elif image_uint8.shape[0] == 1:
            image_uint8 = image_uint8.repeat(3, 1, 1)

        image_float = image_uint8.float() / 255.0
        image_norm = self.normalize(image_float)

        return {
            "image_path": image_path,
            "mask_path": mask_path,
            "image_uint8": image_uint8,
            "image_norm": image_norm,
        }


def collate_tiles(batch: list[dict[str, object]]) -> dict[str, object]:
    return {
        "image_paths": [str(x["image_path"]) for x in batch],
        "mask_paths": [x["mask_path"] for x in batch],
        "image_uint8": torch.stack([x["image_uint8"] for x in batch], dim=0),
        "image_norm": torch.stack([x["image_norm"] for x in batch], dim=0),
    }

