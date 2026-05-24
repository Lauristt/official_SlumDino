from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from dino_slum_analysis.paths import default_dataset_paths, load_dataset_frame, parse_limit


@dataclass(frozen=True)
class LayerSpec:
    name: str
    suffix: str = ""


def load_yaml(path: str | Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        text = Path(path).read_text(encoding="utf-8")
        return minimal_yaml_load(text)
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _strip_yaml_comments(line: str) -> str:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return ""
    return line.split("#", 1)[0].rstrip()


def _parse_yaml_scalar(value: str) -> Any:
    value = value.strip()
    if value == "":
        return None
    if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
        return value[1:-1]
    lowered = value.lower()
    if lowered in {"null", "none", "~"}:
        return None
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if value.startswith("[") and value.endswith("]"):
        inner = value[1:-1].strip()
        if not inner:
            return []
        return [_parse_yaml_scalar(part.strip()) for part in inner.split(",")]
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def minimal_yaml_load(text: str) -> dict[str, Any]:
    """Tiny YAML subset parser used only when PyYAML is unavailable."""

    raw_lines = []
    for line in text.splitlines():
        clean = _strip_yaml_comments(line)
        if clean.strip():
            raw_lines.append((len(clean) - len(clean.lstrip(" ")), clean.strip()))

    def parse_block(index: int, indent: int) -> tuple[Any, int]:
        if index >= len(raw_lines):
            return {}, index
        is_list = raw_lines[index][0] == indent and raw_lines[index][1].startswith("- ")
        if is_list:
            items = []
            while index < len(raw_lines):
                cur_indent, cur = raw_lines[index]
                if cur_indent != indent or not cur.startswith("- "):
                    break
                content = cur[2:].strip()
                index += 1
                if ":" in content and not content.startswith(("'", '"')):
                    item = {}
                    key, rest = content.split(":", 1)
                    key = key.strip()
                    rest = rest.strip()
                    if rest:
                        item[key] = _parse_yaml_scalar(rest)
                    elif index < len(raw_lines) and raw_lines[index][0] > indent:
                        item[key], index = parse_block(index, raw_lines[index][0])
                    else:
                        item[key] = None

                    while index < len(raw_lines) and raw_lines[index][0] > indent:
                        sub_indent, sub = raw_lines[index]
                        if sub.startswith("- "):
                            break
                        if ":" not in sub:
                            raise ValueError(f"Cannot parse YAML line: {sub}")
                        sub_key, sub_rest = sub.split(":", 1)
                        sub_key = sub_key.strip()
                        sub_rest = sub_rest.strip()
                        index += 1
                        if sub_rest:
                            item[sub_key] = _parse_yaml_scalar(sub_rest)
                        elif index < len(raw_lines) and raw_lines[index][0] > sub_indent:
                            item[sub_key], index = parse_block(index, raw_lines[index][0])
                        else:
                            item[sub_key] = None
                    items.append(item)
                elif content:
                    items.append(_parse_yaml_scalar(content))
                elif index < len(raw_lines) and raw_lines[index][0] > indent:
                    value, index = parse_block(index, raw_lines[index][0])
                    items.append(value)
                else:
                    items.append(None)
            return items, index

        mapping = {}
        while index < len(raw_lines):
            cur_indent, cur = raw_lines[index]
            if cur_indent != indent or cur.startswith("- "):
                break
            if ":" not in cur:
                raise ValueError(f"Cannot parse YAML line: {cur}")
            key, rest = cur.split(":", 1)
            key = key.strip()
            rest = rest.strip()
            index += 1
            if rest:
                mapping[key] = _parse_yaml_scalar(rest)
            elif index < len(raw_lines) and raw_lines[index][0] > indent:
                mapping[key], index = parse_block(index, raw_lines[index][0])
            else:
                mapping[key] = None
        return mapping, index

    parsed, final_index = parse_block(0, raw_lines[0][0] if raw_lines else 0)
    if final_index != len(raw_lines):
        raise ValueError("Could not parse the full YAML file with the minimal parser.")
    if not isinstance(parsed, dict):
        raise ValueError("Top-level YAML config must be a mapping.")
    return parsed


def write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def set_nested(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    cursor = config
    for part in parts[:-1]:
        cursor = cursor.setdefault(part, {})
    cursor[parts[-1]] = value


def parse_scalar(value: str) -> Any:
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if lowered in {"none", "null"}:
        return None
    if "," in value:
        return [parse_scalar(item.strip()) for item in value.split(",")]
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def apply_overrides(config: dict[str, Any], overrides: Iterable[str]) -> dict[str, Any]:
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got: {item}")
        key, value = item.split("=", 1)
        set_nested(config, key, parse_scalar(value))
    return config


def resolve_path(project_root: Path, value: str | Path | None, default: Path | None = None) -> Path:
    if value in {None, ""}:
        if default is None:
            raise ValueError("Missing path and no default was supplied.")
        return default
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return project_root / path


def layer_specs_from_config(config: dict[str, Any], feature_dir: Path) -> list[LayerSpec]:
    layer_cfg = config.get("features", {}).get("layers", [{"name": "final", "suffix": ""}])
    if isinstance(layer_cfg, str) and layer_cfg.lower() == "auto":
        return discover_layers(feature_dir)
    layers = []
    for item in layer_cfg:
        if isinstance(item, str):
            layers.append(LayerSpec(name=item, suffix="" if item == "final" else f"_{item}"))
        else:
            layers.append(LayerSpec(name=str(item["name"]), suffix=str(item.get("suffix", ""))))
    return layers


def discover_layers(feature_dir: Path) -> list[LayerSpec]:
    layer_suffixes = set()
    has_final = False
    for path in feature_dir.glob("*.pt"):
        stem = path.stem
        if "_layer" in stem:
            layer_suffixes.add(stem[stem.rfind("_layer") :])
        else:
            has_final = True
    layers = [LayerSpec("final", "")] if has_final else []
    for suffix in sorted(layer_suffixes):
        layers.append(LayerSpec(suffix[1:], suffix))
    return layers


def import_torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError("PyTorch is required to load .pt features and train probes.") from exc
    return torch


def _topk_count(num_patches: int, topk_fraction: float, topk_patches: int | None) -> int:
    if topk_patches is not None:
        return max(1, min(int(topk_patches), num_patches))
    return max(1, min(int(math.ceil(num_patches * float(topk_fraction))), num_patches))


def pool_feature_map(
    feature: Any,
    pooling: str,
    topk_fraction: float = 0.1,
    topk_patches: int | None = None,
) -> Any:
    if feature.ndim != 3:
        raise ValueError(f"Expected [C,H,W] feature map, got {tuple(feature.shape)}")
    c = feature.shape[0]
    flat = feature.reshape(c, -1)
    k = _topk_count(flat.shape[1], topk_fraction=topk_fraction, topk_patches=topk_patches)
    if pooling == "mean":
        return flat.mean(dim=1)
    if pooling == "max":
        return flat.max(dim=1).values
    if pooling == "min":
        return flat.min(dim=1).values
    if pooling == "std":
        return flat.std(dim=1, unbiased=False)
    if pooling == "topk_mean":
        return flat.topk(k=k, dim=1).values.mean(dim=1)
    if pooling == "bottomk_mean":
        return -((-flat).topk(k=k, dim=1).values.mean(dim=1))
    if pooling == "mean_topk":
        return import_torch().cat([flat.mean(dim=1), flat.topk(k=k, dim=1).values.mean(dim=1)], dim=0)
    if pooling == "mil_stats":
        torch = import_torch()
        return torch.cat(
            [
                flat.mean(dim=1),
                flat.max(dim=1).values,
                flat.topk(k=k, dim=1).values.mean(dim=1),
                flat.min(dim=1).values,
                -((-flat).topk(k=k, dim=1).values.mean(dim=1)),
                flat.std(dim=1, unbiased=False),
            ],
            dim=0,
        )
    if pooling == "l2":
        return (feature * feature).sum(dim=(1, 2)).sqrt()
    raise ValueError(f"Unknown pooling method: {pooling}")


def pooling_stats(pooling: str) -> list[str]:
    if pooling in {"mean", "max", "min", "std", "topk_mean", "bottomk_mean", "l2"}:
        return [pooling]
    if pooling == "mean_topk":
        return ["mean", "topk_mean"]
    if pooling == "mil_stats":
        return ["mean", "max", "topk_mean", "min", "bottomk_mean", "std"]
    raise ValueError(f"Unknown pooling method: {pooling}")


def pooled_feature_metadata(total_dim: int, pooling: str) -> pd.DataFrame:
    stats = pooling_stats(pooling)
    if total_dim % len(stats) != 0:
        raise ValueError(f"Cannot infer channels: total_dim={total_dim}, pooling={pooling}")
    channels = total_dim // len(stats)
    rows = []
    feature = 0
    for stat in stats:
        for channel in range(channels):
            rows.append({"feature": feature, "channel": channel, "spatial_stat": stat})
            feature += 1
    return pd.DataFrame(rows)


def load_layer_matrix(
    df: pd.DataFrame,
    feature_dir: Path,
    layer: LayerSpec,
    pooling: str,
    topk_fraction: float = 0.1,
    topk_patches: int | None = None,
) -> tuple[np.ndarray, list[int], list[str]]:
    torch = import_torch()
    vectors = []
    row_indices = []
    stems = []
    for idx, row in df.iterrows():
        stem = Path(row["x_location"]).stem
        feature_path = feature_dir / f"{stem}{layer.suffix}.pt"
        if not feature_path.exists():
            continue
        feature = torch.load(feature_path, map_location="cpu").float()
        vector = pool_feature_map(
            feature,
            pooling=pooling,
            topk_fraction=topk_fraction,
            topk_patches=topk_patches,
        ).numpy()
        vectors.append(vector)
        row_indices.append(idx)
        stems.append(stem)
    if not vectors:
        raise RuntimeError(f"No features found for layer {layer.name} with suffix {layer.suffix!r}.")
    return np.stack(vectors), row_indices, stems


def labels_from_frame(df: pd.DataFrame, label_column: str, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    continuous = df[label_column].fillna(0.0).astype(float).to_numpy()
    binary = (continuous > threshold).astype(np.float32)
    return binary, continuous


def split_indices(
    df: pd.DataFrame,
    split_column: str,
    train_values: Iterable[str],
    val_values: Iterable[str],
    test_values: Iterable[str],
    random_val_fraction: float,
    seed: int,
) -> dict[str, np.ndarray]:
    if split_column in df.columns:
        split = df[split_column].astype(str)
        train = df.index[split.isin([str(x) for x in train_values])].to_numpy()
        val = df.index[split.isin([str(x) for x in val_values])].to_numpy()
        test = df.index[split.isin([str(x) for x in test_values])].to_numpy()
    else:
        train = df.index.to_numpy()
        val = np.array([], dtype=int)
        test = np.array([], dtype=int)

    if len(train) == 0:
        train = df.index.to_numpy()

    if len(val) == 0 and random_val_fraction > 0 and len(train) > 2:
        rng = np.random.default_rng(seed)
        shuffled = train.copy()
        rng.shuffle(shuffled)
        n_val = max(1, int(round(len(shuffled) * random_val_fraction)))
        val = shuffled[:n_val]
        train = shuffled[n_val:]

    return {
        "train": np.asarray(train, dtype=int),
        "val": np.asarray(val, dtype=int),
        "test": np.asarray(test, dtype=int),
    }


def remap_split_indices(global_splits: dict[str, np.ndarray], row_indices: list[int]) -> dict[str, np.ndarray]:
    row_to_local = {row_idx: local_idx for local_idx, row_idx in enumerate(row_indices)}
    mapped = {}
    for split_name, indices in global_splits.items():
        mapped[split_name] = np.asarray([row_to_local[i] for i in indices if i in row_to_local], dtype=int)
    return mapped


def prepare_dataframe(config: dict[str, Any]) -> tuple[Path, pd.DataFrame, dict[str, np.ndarray]]:
    project_root = Path(config["project_root"]).expanduser().resolve()
    dataset_cfg = config.get("dataset", {})
    run_cfg = config.get("run", {})
    csv_default, _ = default_dataset_paths(project_root, dataset_cfg.get("name", "Mumbai_MD_2001"))
    csv_path = resolve_path(project_root, dataset_cfg.get("csv_path"), default=csv_default)
    df = load_dataset_frame(
        csv_path=csv_path,
        project_root=project_root,
        limit=run_cfg.get("limit", "all"),
        selection=run_cfg.get("selection", "all"),
        seed=int(run_cfg.get("seed", 42)),
    )
    splits = split_indices(
        df,
        split_column=dataset_cfg.get("split_column", "dataset_part"),
        train_values=dataset_cfg.get("train_values", ["Train"]),
        val_values=dataset_cfg.get("val_values", ["Validation"]),
        test_values=dataset_cfg.get("test_values", []),
        random_val_fraction=float(dataset_cfg.get("random_val_fraction", 0.2)),
        seed=int(run_cfg.get("seed", 42)),
    )
    return project_root, df, splits


def standardize_from_train(x: np.ndarray, train_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x[train_idx].mean(axis=0, keepdims=True)
    std = x[train_idx].std(axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return (x - mean) / std, mean.squeeze(0), std.squeeze(0)


def choose_backend(requested: str) -> str:
    requested = requested.lower()
    if requested in {"cpu", "gpu"}:
        return requested
    if requested != "auto":
        raise ValueError(f"Unknown backend: {requested}")
    torch = import_torch()
    return "gpu" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        torch = import_torch()
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def resolve_feature_dir(config: dict[str, Any], project_root: Path) -> Path:
    feature_value = config.get("features", {}).get("feature_dir")
    return resolve_path(project_root, feature_value, default=project_root / "Code_RAs" / "Yuting" / "Output" / "features")


def resolve_output_dir(config: dict[str, Any], project_root: Path) -> Path:
    output_value = config.get("run", {}).get("output_dir")
    return resolve_path(project_root, output_value, default=project_root / "Rounds" / "outputs" / "weak_supervision")


def finite_or_nan(value: float) -> float:
    return float(value) if math.isfinite(float(value)) else float("nan")
