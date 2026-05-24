from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .sae import load_sae_checkpoint
from .sae_data import PatchFeatureRecord, load_feature_chw, patch_labels_for_record, token_batches_for_feature


def resolve_device(requested: str) -> str:
    requested = requested.lower()
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if requested not in {"cpu", "cuda"}:
        raise ValueError(f"Unknown device: {requested}")
    return requested


def parse_latents(value: str | None) -> list[int] | None:
    if value is None or not str(value).strip():
        return None
    return [int(item.strip()) for item in str(value).split(",") if item.strip()]


def split_names(value: str) -> set[str]:
    names = {item.strip().lower() for item in value.split(",") if item.strip()}
    return names or {"all"}


def load_records(path: str | Path) -> list[PatchFeatureRecord]:
    df = pd.read_csv(path)
    required = {"csv_row", "split", "stem", "feature_path", "image_path", "mask_path", "slum_coverage"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns in feature_records.csv: {missing}")

    records: list[PatchFeatureRecord] = []
    for _, row in df.iterrows():
        mask_path = None if pd.isna(row["mask_path"]) or str(row["mask_path"]).strip() == "" else str(row["mask_path"])
        records.append(
            PatchFeatureRecord(
                csv_row=int(row["csv_row"]),
                split=str(row["split"]),
                stem=str(row["stem"]),
                feature_path=Path(str(row["feature_path"])),
                image_path=str(row["image_path"]),
                mask_path=mask_path,
                slum_coverage=float(row["slum_coverage"]),
            )
        )
    return records


def filter_records(records: list[PatchFeatureRecord], splits: str) -> list[PatchFeatureRecord]:
    selected = split_names(splits)
    if "all" in selected:
        return records
    return [record for record in records if record.split.lower() in selected]


def choose_latents_from_metrics(metrics_path: str | Path, metric: str, top_latents: int) -> list[int]:
    df = pd.read_csv(metrics_path)
    if "latent" not in df.columns:
        raise ValueError(f"`latent` column missing from {metrics_path}")
    if metric not in df.columns:
        raise ValueError(f"`{metric}` column missing from {metrics_path}")
    return df.sort_values(metric, ascending=False)["latent"].dropna().astype(int).head(top_latents).tolist()


def infer_default_path(sae_dir: Path, relative: str) -> Path:
    path = sae_dir / relative
    return path


def best_patch_per_tile(
    model: torch.nn.Module,
    record: PatchFeatureRecord,
    selected_latents: list[int],
    mean: torch.Tensor,
    std: torch.Tensor,
    device: str,
    batch_size: int,
    slum_patch_threshold: float,
) -> dict[int, tuple[float, int, int, float]]:
    feature = load_feature_chw(record.feature_path)
    _, h, w = feature.shape
    labels = patch_labels_for_record(record, feature_hw=(int(h), int(w)), slum_patch_threshold=slum_patch_threshold)
    coverage_np = None if labels is None else labels[1]

    torch_device = torch.device(device)
    latent_index = torch.as_tensor(selected_latents, dtype=torch.long, device=torch_device)
    best_value = torch.full((len(selected_latents),), -float("inf"), dtype=torch.float32, device=torch_device)
    best_patch = torch.zeros((len(selected_latents),), dtype=torch.long, device=torch_device)

    cursor = 0
    with torch.no_grad():
        for batch in token_batches_for_feature(feature, mean.cpu(), std.cpu(), batch_size=batch_size):
            z = model.encode(batch.to(torch_device, non_blocking=True)).index_select(1, latent_index)
            values, local_indices = z.max(dim=0)
            improved = values > best_value
            best_value = torch.where(improved, values, best_value)
            best_patch = torch.where(improved, local_indices + cursor, best_patch)
            cursor += int(len(batch))

    out: dict[int, tuple[float, int, int, float]] = {}
    for offset, latent in enumerate(selected_latents):
        patch_idx = int(best_patch[offset].detach().cpu())
        patch_y = int(patch_idx // w)
        patch_x = int(patch_idx % w)
        frac = float(coverage_np[patch_idx]) if coverage_np is not None else float("nan")
        out[int(latent)] = (float(best_value[offset].detach().cpu()), patch_y, patch_x, frac)
    return out


def find_tile_balanced_examples(
    model: torch.nn.Module,
    records: list[PatchFeatureRecord],
    latents: Iterable[int],
    mean: torch.Tensor,
    std: torch.Tensor,
    device: str,
    batch_size: int,
    slum_patch_threshold: float,
    examples_per_latent: int,
) -> dict[int, list[tuple[float, int, int, int, float]]]:
    selected_latents = [int(latent) for latent in latents]
    candidates: dict[int, list[tuple[float, int, int, int, float]]] = {latent: [] for latent in selected_latents}
    model = model.to(device).eval()

    for rec_idx, record in enumerate(tqdm(records, desc="Tile-balanced SAE examples")):
        per_tile = best_patch_per_tile(
            model=model,
            record=record,
            selected_latents=selected_latents,
            mean=mean,
            std=std,
            device=device,
            batch_size=batch_size,
            slum_patch_threshold=slum_patch_threshold,
        )
        for latent, (value, patch_y, patch_x, frac) in per_tile.items():
            if math.isfinite(value):
                candidates[latent].append((value, int(rec_idx), int(patch_y), int(patch_x), float(frac)))

    return {
        latent: sorted(items, key=lambda item: item[0], reverse=True)[:examples_per_latent]
        for latent, items in candidates.items()
    }


def summarize_examples(examples_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if examples_df.empty:
        return pd.DataFrame()
    for latent, group in examples_df.groupby("latent", sort=True):
        group = group.sort_values("rank")
        hit = group["patch_slum_fraction"] > 0
        rows.append(
            {
                "latent": int(latent),
                "n_examples": int(len(group)),
                "mask_precision_gt_0": float(hit.mean()),
                "slum_fraction_mean": float(group["patch_slum_fraction"].mean()),
                "slum_fraction_median": float(group["patch_slum_fraction"].median()),
                "activation_mean": float(group["activation"].mean()),
                "activation_max": float(group["activation"].max()),
                "unique_tiles": int(group["stem"].nunique()),
                "dominant_stem": str(group["stem"].value_counts().index[0]) if len(group) else "",
                "dominant_stem_share": float(group["stem"].value_counts().iloc[0] / len(group)) if len(group) else float("nan"),
            }
        )
    return pd.DataFrame(rows).sort_values(["mask_precision_gt_0", "slum_fraction_mean"], ascending=[False, False])


def write_readme(output_dir: Path, args: argparse.Namespace, latents: list[int], records: list[PatchFeatureRecord]) -> None:
    lines = [
        "# Tile-Balanced SAE Top Examples",
        "",
        "This directory was generated without changing the original SAE run outputs.",
        "",
        "Selection rule:",
        "",
        "```text",
        "For each latent:",
        "  for each eval tile, keep only the single strongest patch for that latent",
        "  then rank those tile-level candidates globally",
        "  save the top examples_per_latent overlays",
        "```",
        "",
        f"SAE dir: `{args.sae_dir}`",
        f"Splits: `{args.splits}`",
        f"Records used: {len(records)}",
        f"Latents: {', '.join(str(x) for x in latents)}",
        f"Examples per latent: {args.examples_per_latent}",
        f"Device: `{args.device}`",
        "",
        "Outputs:",
        "",
        "- `top_examples_tile_balanced.csv`: one row per generated overlay.",
        "- `latent_tile_balanced_summary.csv`: per-latent mask-overlap and tile-spread summary.",
        "- `latentXXXX/`: overlay images for each latent.",
    ]
    (output_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> Path:
    sae_dir = Path(args.sae_dir).expanduser().resolve()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve() if args.checkpoint else infer_default_path(sae_dir, "checkpoints/sae.pt")
    records_path = Path(args.feature_records).expanduser().resolve() if args.feature_records else infer_default_path(sae_dir, "feature_records.csv")
    metrics_path = Path(args.latent_metrics).expanduser().resolve() if args.latent_metrics else infer_default_path(sae_dir, "latent_metrics.csv")
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else sae_dir / "top_examples_tile_balanced"
    output_dir.mkdir(parents=True, exist_ok=True)

    latents = parse_latents(args.latents)
    if latents is None:
        latents = choose_latents_from_metrics(metrics_path, metric=args.metric, top_latents=int(args.top_latents))
    if not latents:
        raise ValueError("No latents selected.")

    records = filter_records(load_records(records_path), splits=args.splits)
    if not records:
        raise RuntimeError(f"No feature records remain after split filtering: {args.splits}")

    device = resolve_device(args.device)
    model, mean, std, _ = load_sae_checkpoint(checkpoint_path, map_location="cpu")
    from .sae_analysis import save_top_latent_overlays

    examples = find_tile_balanced_examples(
        model=model,
        records=records,
        latents=latents,
        mean=mean,
        std=std,
        device=device,
        batch_size=int(args.batch_size),
        slum_patch_threshold=float(args.slum_patch_threshold),
        examples_per_latent=int(args.examples_per_latent),
    )
    examples_df = save_top_latent_overlays(
        model=model,
        records=records,
        latents=latents,
        examples=examples,
        mean=mean,
        std=std,
        output_dir=output_dir,
        device=device,
        batch_size=int(args.batch_size),
        cmap=args.cmap,
        alpha=float(args.alpha),
    )
    examples_df.to_csv(output_dir / "top_examples_tile_balanced.csv", index=False)
    summarize_examples(examples_df).to_csv(output_dir / "latent_tile_balanced_summary.csv", index=False)
    write_readme(output_dir, args=args, latents=latents, records=records)
    return output_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate tile-balanced SAE top examples from an existing SAE layer output.")
    parser.add_argument("--sae-dir", required=True, help="Layer output directory, e.g. Rounds/outputs/sae_mumbai_train_val/final")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--feature-records", default=None)
    parser.add_argument("--latent-metrics", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--latents", default=None, help="Comma-separated latent IDs. If omitted, select from latent_metrics.")
    parser.add_argument("--metric", default="roc_auc", help="Metric used when --latents is omitted.")
    parser.add_argument("--top-latents", type=int, default=12)
    parser.add_argument("--examples-per-latent", type=int, default=20)
    parser.add_argument("--splits", default="val", help="Comma-separated splits to use, or 'all'.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--slum-patch-threshold", type=float, default=0.0)
    parser.add_argument("--cmap", default="magma")
    parser.add_argument("--alpha", type=float, default=0.45)
    return parser


def main() -> None:
    output_dir = run(build_parser().parse_args())
    print(f"Tile-balanced SAE examples saved to: {output_dir}")


if __name__ == "__main__":
    main()
