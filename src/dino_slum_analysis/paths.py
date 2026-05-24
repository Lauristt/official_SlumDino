from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd


PROJECT_MARKER = "DINO_Feature_Discriminative_Analysis"
MASK_COLUMNS = ("y_location", "label_path", "mask_path", "target_path")


def resolve_project_root(project_root: Optional[str | Path] = None) -> Path:
    if project_root is not None:
        return Path(project_root).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


def default_dataset_paths(project_root: str | Path, dataset_name: str) -> tuple[Path, Path]:
    root = Path(project_root)
    dataset_dir = root / "Dataset" / dataset_name
    return dataset_dir / "dataset.csv", dataset_dir / "dataset.json"


def resolve_colab_path(path_value: object, project_root: str | Path) -> object:
    if pd.isna(path_value):
        return path_value

    path_str = str(path_value)
    if not path_str:
        return path_value

    path = Path(path_str).expanduser()
    if path.exists():
        return str(path)

    parts = path_str.split("/")
    if PROJECT_MARKER in parts:
        idx = parts.index(PROJECT_MARKER)
        suffix = Path(*parts[idx + 1 :])
        candidate = Path(project_root) / suffix
        return str(candidate)

    return path_str


def resolve_dataframe_paths(df: pd.DataFrame, project_root: str | Path) -> pd.DataFrame:
    out = df.copy()
    for col in ("x_location", *MASK_COLUMNS):
        if col in out.columns:
            source_col = f"source_{col}"
            if source_col not in out.columns:
                out[source_col] = out[col]
            out[col] = out[col].map(lambda value: resolve_colab_path(value, project_root))
    return out


def parse_limit(limit: Optional[str | int]) -> Optional[int]:
    if limit is None:
        return None
    if isinstance(limit, int):
        return limit
    limit_str = str(limit).strip().lower()
    if limit_str in {"", "all", "none"}:
        return None
    parsed = int(limit_str)
    if parsed < 0:
        raise ValueError("limit must be non-negative or 'all'")
    return parsed


def limit_dataframe(
    df: pd.DataFrame,
    limit: Optional[str | int] = None,
    selection: str = "all",
    seed: int = 42,
) -> pd.DataFrame:
    n = parse_limit(limit)
    if n is None or n >= len(df):
        return df.reset_index(drop=True)

    if selection == "all":
        selection = "head"

    if selection == "head":
        return df.head(n).reset_index(drop=True)

    if selection == "random":
        return df.sample(n=n, random_state=seed).reset_index(drop=True)

    if selection == "slum_first":
        if "slum_coverage" not in df.columns:
            return df.head(n).reset_index(drop=True)
        return df.sort_values("slum_coverage", ascending=False).head(n).reset_index(drop=True)

    if selection == "mixed":
        if "slum_coverage" not in df.columns:
            return df.sample(n=n, random_state=seed).reset_index(drop=True)
        pos = df[df["slum_coverage"].fillna(0) > 0]
        neg = df[df["slum_coverage"].fillna(0) <= 0]
        n_pos = min(len(pos), max(1, n // 2))
        n_neg = min(len(neg), n - n_pos)
        chunks = []
        if n_pos:
            chunks.append(pos.sample(n=n_pos, random_state=seed))
        if n_neg:
            chunks.append(neg.sample(n=n_neg, random_state=seed + 1))
        out = pd.concat(chunks, axis=0)
        if len(out) < n:
            remaining = df.drop(out.index, errors="ignore")
            out = pd.concat([out, remaining.sample(n=n - len(out), random_state=seed + 2)])
        return out.sample(frac=1, random_state=seed + 3).reset_index(drop=True)

    raise ValueError(f"Unknown selection strategy: {selection}")


def load_dataset_frame(
    csv_path: str | Path,
    project_root: str | Path,
    limit: Optional[str | int] = None,
    selection: str = "all",
    seed: int = 42,
) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = resolve_dataframe_paths(df, project_root)
    return limit_dataframe(df, limit=limit, selection=selection, seed=seed)

