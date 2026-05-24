from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm


@dataclass(frozen=True)
class PatchFeatureRecord:
    csv_row: int
    split: str
    stem: str
    feature_path: Path
    image_path: str
    mask_path: str | None
    slum_coverage: float


def parse_optional_int(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"", "all", "none", "null"}:
            return None
        parsed = int(lowered)
    else:
        parsed = int(value)
    if parsed <= 0:
        raise ValueError(f"Expected a positive integer or 'all', got {value!r}.")
    return parsed


def parse_split_names(value: object, default: Iterable[str] = ("all",)) -> list[str]:
    if value is None:
        return [str(item) for item in default]
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return [str(item) for item in value]


def select_records_by_split(records: list[PatchFeatureRecord], split_names: Iterable[str]) -> list[PatchFeatureRecord]:
    selected = {str(name).lower() for name in split_names}
    if "all" in selected:
        return list(records)
    return [record for record in records if record.split.lower() in selected]


def split_lookup_from_indices(splits: dict[str, np.ndarray]) -> dict[int, str]:
    lookup: dict[int, str] = {}
    for split_name, indices in splits.items():
        for idx in indices:
            lookup[int(idx)] = split_name
    return lookup


def build_feature_records(
    df: pd.DataFrame,
    splits: dict[str, np.ndarray],
    feature_dir: Path,
    layer_name: str,
    layer_suffix: str,
    label_column: str = "slum_coverage",
) -> tuple[list[PatchFeatureRecord], pd.DataFrame]:
    split_lookup = split_lookup_from_indices(splits)
    records: list[PatchFeatureRecord] = []
    skipped = []
    for idx, row in df.iterrows():
        stem = Path(str(row["x_location"])).stem
        feature_path = feature_dir / f"{stem}{layer_suffix}.pt"
        if not feature_path.exists():
            skipped.append({"csv_row": int(idx), "stem": stem, "layer": layer_name, "reason": "missing_feature"})
            continue
        mask_path = None
        for col in ("y_location", "label_path", "mask_path", "target_path"):
            if col in row.index and pd.notna(row[col]) and str(row[col]).strip():
                mask_path = str(row[col])
                break
        records.append(
            PatchFeatureRecord(
                csv_row=int(idx),
                split=split_lookup.get(int(idx), "unsplit"),
                stem=stem,
                feature_path=feature_path,
                image_path=str(row["x_location"]),
                mask_path=mask_path,
                slum_coverage=float(row.get(label_column, 0.0) or 0.0),
            )
        )
    return records, pd.DataFrame(skipped)


def safe_torch_load(path: str | Path, map_location: str | torch.device = "cpu") -> torch.Tensor:
    try:
        obj = torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        obj = torch.load(path, map_location=map_location)
    if not isinstance(obj, torch.Tensor):
        raise TypeError(f"Expected tensor feature file at {path}, got {type(obj)!r}.")
    return obj


def load_feature_chw(path: str | Path) -> torch.Tensor:
    feature = safe_torch_load(path, map_location="cpu").float()
    if feature.ndim != 3:
        raise ValueError(f"Expected [C,H,W] tensor at {path}, got {tuple(feature.shape)}.")
    return feature


def flatten_feature_to_tokens(feature_chw: torch.Tensor) -> torch.Tensor:
    if feature_chw.ndim != 3:
        raise ValueError(f"Expected [C,H,W], got {tuple(feature_chw.shape)}.")
    return feature_chw.permute(1, 2, 0).reshape(-1, feature_chw.shape[0]).contiguous()


def sample_token_rows(tokens: torch.Tensor, patches_per_tile: int | None, rng: np.random.Generator) -> torch.Tensor:
    if patches_per_tile is None or patches_per_tile >= len(tokens):
        return tokens
    indices = rng.choice(len(tokens), size=patches_per_tile, replace=False)
    return tokens[torch.as_tensor(indices, dtype=torch.long)]


def load_patch_tokens(
    record: PatchFeatureRecord,
    patches_per_tile: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, tuple[int, int]]:
    feature = load_feature_chw(record.feature_path)
    _, h, w = feature.shape
    tokens = flatten_feature_to_tokens(feature)
    if patches_per_tile is not None:
        tokens = sample_token_rows(tokens, patches_per_tile=patches_per_tile, rng=rng or np.random.default_rng())
    return tokens, (int(h), int(w))


def standardize_tokens(tokens: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (tokens - mean.view(1, -1)) / std.view(1, -1)


def estimate_token_count(
    records: list[PatchFeatureRecord],
    patches_per_tile: int | None,
    max_tokens: int | None,
    desc: str = "Counting tokens",
) -> int:
    total = 0
    for record in tqdm(records, desc=desc):
        feature = load_feature_chw(record.feature_path)
        n = int(feature.shape[1] * feature.shape[2])
        if patches_per_tile is not None:
            n = min(n, patches_per_tile)
        total += n
        if max_tokens is not None and total >= max_tokens:
            return int(max_tokens)
    return total


def compute_token_stats(
    records: list[PatchFeatureRecord],
    patches_per_tile: int | None = None,
    max_tokens: int | None = None,
    seed: int = 42,
    desc: str = "Computing token stats",
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    rng = np.random.default_rng(seed)
    total = 0
    sum_x = None
    sum_x2 = None
    for record in tqdm(records, desc=desc):
        tokens, _ = load_patch_tokens(record, patches_per_tile=patches_per_tile, rng=rng)
        if max_tokens is not None:
            remaining = max_tokens - total
            if remaining <= 0:
                break
            tokens = tokens[:remaining]
        tokens64 = tokens.double()
        if sum_x is None:
            sum_x = torch.zeros(tokens.shape[1], dtype=torch.float64)
            sum_x2 = torch.zeros(tokens.shape[1], dtype=torch.float64)
        sum_x += tokens64.sum(dim=0)
        sum_x2 += (tokens64 * tokens64).sum(dim=0)
        total += int(tokens.shape[0])
        if max_tokens is not None and total >= max_tokens:
            break
    if total == 0 or sum_x is None or sum_x2 is None:
        raise RuntimeError("No SAE training tokens were loaded.")
    mean = sum_x / total
    var = torch.clamp(sum_x2 / total - mean * mean, min=0.0)
    std = torch.sqrt(var)
    std = torch.where(std < 1e-6, torch.ones_like(std), std)
    summary = {
        "n_tokens": int(total),
        "feature_dim": int(mean.numel()),
        "mean_abs": float(mean.abs().mean()),
        "std_mean": float(std.mean()),
        "std_min": float(std.min()),
        "std_max": float(std.max()),
    }
    return mean.float(), std.float(), summary


def iter_token_batches(
    records: list[PatchFeatureRecord],
    batch_size: int,
    mean: torch.Tensor,
    std: torch.Tensor,
    patches_per_tile: int | None = None,
    max_tokens: int | None = None,
    shuffle_records: bool = True,
    shuffle_patches: bool = True,
    seed: int = 42,
) -> Iterator[torch.Tensor]:
    rng = np.random.default_rng(seed)
    order = np.arange(len(records))
    if shuffle_records:
        rng.shuffle(order)

    buffer: list[torch.Tensor] = []
    buffered = 0
    yielded = 0

    def pop_batch() -> torch.Tensor:
        nonlocal buffer, buffered
        merged = torch.cat(buffer, dim=0)
        batch = merged[:batch_size]
        rest = merged[batch_size:]
        buffer = [rest] if len(rest) else []
        buffered = int(len(rest))
        return batch

    for rec_idx in order:
        if max_tokens is not None and yielded + buffered >= max_tokens:
            break
        tokens, _ = load_patch_tokens(records[int(rec_idx)], patches_per_tile=patches_per_tile, rng=rng)
        if shuffle_patches and len(tokens) > 1:
            perm = torch.as_tensor(rng.permutation(len(tokens)), dtype=torch.long)
            tokens = tokens[perm]
        if max_tokens is not None:
            remaining = max_tokens - yielded - buffered
            if remaining <= 0:
                break
            tokens = tokens[:remaining]
        tokens = standardize_tokens(tokens, mean, std)
        buffer.append(tokens)
        buffered += int(len(tokens))
        while buffered >= batch_size:
            batch = pop_batch()
            yielded += int(len(batch))
            yield batch

    if buffered:
        batch = torch.cat(buffer, dim=0)
        if max_tokens is not None:
            batch = batch[: max_tokens - yielded]
        if len(batch):
            yield batch


def mask_fraction_to_feature_grid(mask_path: str | Path | None, feature_hw: tuple[int, int]) -> np.ndarray | None:
    if mask_path is None:
        return None
    path = Path(mask_path)
    if not path.exists():
        return None
    mask = Image.open(path).convert("L")
    arr = (np.asarray(mask, dtype=np.float32) > 0).astype(np.float32)
    tensor = torch.from_numpy(arr)[None, None, ...]
    pooled = F.interpolate(tensor, size=feature_hw, mode="area").squeeze().numpy()
    return np.clip(pooled, 0.0, 1.0).astype(np.float32)


def patch_labels_for_record(
    record: PatchFeatureRecord,
    feature_hw: tuple[int, int],
    slum_patch_threshold: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    coverage = mask_fraction_to_feature_grid(record.mask_path, feature_hw=feature_hw)
    if coverage is None:
        return None
    binary = (coverage.reshape(-1) > float(slum_patch_threshold)).astype(np.uint8)
    return binary, coverage.reshape(-1).astype(np.float32)


def token_batches_for_feature(
    feature_chw: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    batch_size: int,
) -> Iterator[torch.Tensor]:
    tokens = standardize_tokens(flatten_feature_to_tokens(feature_chw), mean, std)
    for start in range(0, len(tokens), batch_size):
        yield tokens[start : start + batch_size]


def count_patch_tokens(records: list[PatchFeatureRecord], patches_per_tile: int | None = None) -> int:
    total = 0
    for record in records:
        feature = load_feature_chw(record.feature_path)
        n = int(feature.shape[1] * feature.shape[2])
        total += n if patches_per_tile is None else min(n, patches_per_tile)
    return total


def layer_shape_summary(records: list[PatchFeatureRecord]) -> dict[str, int]:
    if not records:
        return {"n_records": 0, "feature_dim": 0, "feature_h": 0, "feature_w": 0, "patches_per_tile": 0}
    feature = load_feature_chw(records[0].feature_path)
    c, h, w = feature.shape
    return {
        "n_records": int(len(records)),
        "feature_dim": int(c),
        "feature_h": int(h),
        "feature_w": int(w),
        "patches_per_tile": int(h * w),
    }


def ceil_div(a: int, b: int) -> int:
    return int(math.ceil(a / b))
