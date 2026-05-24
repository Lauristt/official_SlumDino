from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .paths import default_dataset_paths, load_dataset_frame, resolve_project_root
from .visualization import (
    extract_boundary,
    load_mask,
    normalize_map,
    read_image_hwc,
    resize_map_to_image,
    save_heatmap_png,
    save_overlay_png,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Channel-wise DINO feature diagnostics against slum masks.")
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--dataset-name", default="Mumbai_MD_2001")
    parser.add_argument("--csv-path", default=None)
    parser.add_argument("--feature-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--feature-suffix", default="")
    parser.add_argument("--limit", default="all")
    parser.add_argument("--selection", default="all", choices=["all", "head", "random", "mixed", "slum_first"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-patches-per-tile", default="256", help="Integer or 'all'.")
    parser.add_argument("--visualize-top-k", type=int, default=12)
    parser.add_argument("--max-visualizations", type=int, default=8)
    parser.add_argument("--slum-tile-threshold", type=float, default=0.0)
    parser.add_argument("--cmap", default="magma")
    parser.add_argument("--alpha", type=float, default=0.45)
    return parser


def parse_patch_limit(value: str) -> int | None:
    if value is None:
        return None
    value = str(value).strip().lower()
    if value in {"all", "none", ""}:
        return None
    parsed = int(value)
    if parsed <= 0:
        raise ValueError("--max-patches-per-tile must be positive or 'all'")
    return parsed


def update_sums(
    x: np.ndarray,
    y: np.ndarray,
    sum_pos: np.ndarray,
    sum_sq_pos: np.ndarray,
    sum_neg: np.ndarray,
    sum_sq_neg: np.ndarray,
) -> tuple[int, int]:
    pos = y > 0
    neg = ~pos
    if pos.any():
        xp = x[pos]
        sum_pos += xp.sum(axis=0)
        sum_sq_pos += (xp * xp).sum(axis=0)
    if neg.any():
        xn = x[neg]
        sum_neg += xn.sum(axis=0)
        sum_sq_neg += (xn * xn).sum(axis=0)
    return int(pos.sum()), int(neg.sum())


def pearson_by_channel(tile_means: np.ndarray, target: np.ndarray) -> np.ndarray:
    x = tile_means - tile_means.mean(axis=0, keepdims=True)
    y = target - target.mean()
    denom = np.sqrt((x * x).sum(axis=0)) * np.sqrt(float((y * y).sum())) + 1e-12
    return (x * y[:, None]).sum(axis=0) / denom


def choose_visual_tiles(df: pd.DataFrame, max_visualizations: int, threshold: float) -> pd.DataFrame:
    if "slum_coverage" not in df.columns:
        return df.head(max_visualizations)
    candidates = df[df["slum_coverage"].fillna(0) > threshold]
    if candidates.empty:
        candidates = df
    return candidates.sort_values("slum_coverage", ascending=False).head(max_visualizations)


def save_channel_visuals(
    channels: list[int],
    visual_df: pd.DataFrame,
    feature_dir: Path,
    feature_suffix: str,
    output_dir: Path,
    cmap: str,
    alpha: float,
) -> None:
    heat_dir = output_dir / "top_channel_heatmaps"
    overlay_dir = output_dir / "top_channel_overlays"
    for _, row in visual_df.iterrows():
        stem = Path(row["x_location"]).stem
        feat_path = feature_dir / f"{stem}{feature_suffix}.pt"
        if not feat_path.exists():
            continue
        feat = torch.load(feat_path, map_location="cpu").float()
        image = read_image_hwc(row["x_location"])
        boundary = extract_boundary(load_mask(row.get("y_location"), out_hw=(image.shape[0], image.shape[1])))
        for channel in channels:
            channel_map = normalize_map(feat[channel].numpy())
            resized = resize_map_to_image(channel_map, out_hw=(image.shape[0], image.shape[1]))
            base = f"{stem}_channel{channel:04d}"
            save_heatmap_png(resized, heat_dir / f"{base}.png", cmap=cmap)
            save_overlay_png(image, resized, overlay_dir / f"{base}_overlay.png", boundary=boundary, cmap=cmap, alpha=alpha)


def run(args: argparse.Namespace) -> Path:
    project_root = resolve_project_root(args.project_root)
    csv_path, _ = default_dataset_paths(project_root, args.dataset_name)
    csv_path = Path(args.csv_path) if args.csv_path else csv_path
    feature_dir = Path(args.feature_dir) if args.feature_dir else project_root / "Code_RAs" / "Yuting" / "Output" / "features"
    output_dir = Path(args.output_dir) if args.output_dir else project_root / "Code_RAs" / "Yuting" / "ChannelWise"
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset_frame(csv_path, project_root, limit=args.limit, selection=args.selection, seed=args.seed)
    patch_limit = parse_patch_limit(args.max_patches_per_tile)
    rng = np.random.default_rng(args.seed)

    sum_pos = sum_sq_pos = sum_neg = sum_sq_neg = None
    n_pos = 0
    n_neg = 0
    tile_means = []
    tile_targets = []
    tile_records = []
    skipped = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Channel-wise stats"):
        stem = Path(row["x_location"]).stem
        feat_path = feature_dir / f"{stem}{args.feature_suffix}.pt"
        if not feat_path.exists():
            skipped.append({"stem": stem, "reason": "missing_feature"})
            continue
        feat = torch.load(feat_path, map_location="cpu").float()
        if feat.ndim != 3:
            skipped.append({"stem": stem, "reason": f"bad_feature_shape_{tuple(feat.shape)}"})
            continue

        c, h, w = feat.shape
        if sum_pos is None:
            sum_pos = np.zeros(c, dtype=np.float64)
            sum_sq_pos = np.zeros(c, dtype=np.float64)
            sum_neg = np.zeros(c, dtype=np.float64)
            sum_sq_neg = np.zeros(c, dtype=np.float64)

        tile_mean = feat.mean(dim=(1, 2)).numpy()
        slum_coverage = float(row.get("slum_coverage", 0.0))
        tile_means.append(tile_mean)
        tile_targets.append(slum_coverage)

        mask = load_mask(row.get("y_location"), out_hw=(h, w))
        if mask is None:
            skipped.append({"stem": stem, "reason": "missing_mask"})
            continue

        x = feat.permute(1, 2, 0).reshape(-1, c).numpy()
        y = mask.reshape(-1).astype(np.uint8)
        if patch_limit is not None and patch_limit < len(y):
            idx = rng.choice(len(y), size=patch_limit, replace=False)
            x = x[idx]
            y = y[idx]

        added_pos, added_neg = update_sums(x, y, sum_pos, sum_sq_pos, sum_neg, sum_sq_neg)
        n_pos += added_pos
        n_neg += added_neg
        tile_records.append(
            {
                "stem": stem,
                "slum_coverage_csv": slum_coverage,
                "slum_fraction_patch_grid": float(mask.mean()),
                "patches_used": int(len(y)),
                "positive_patches_used": int(added_pos),
                "negative_patches_used": int(added_neg),
                "feature_path": str(feat_path),
            }
        )

    if sum_pos is None or not tile_means:
        raise RuntimeError("No feature files were loaded. Check --feature-dir and --feature-suffix.")

    tile_means_np = np.stack(tile_means)
    tile_targets_np = np.asarray(tile_targets, dtype=np.float64)
    tile_corr = pearson_by_channel(tile_means_np, tile_targets_np)

    mean_pos = sum_pos / max(n_pos, 1)
    mean_neg = sum_neg / max(n_neg, 1)
    var_pos = np.maximum(sum_sq_pos / max(n_pos, 1) - mean_pos * mean_pos, 0.0)
    var_neg = np.maximum(sum_sq_neg / max(n_neg, 1) - mean_neg * mean_neg, 0.0)
    pooled = np.sqrt(((max(n_pos - 1, 1) * var_pos) + (max(n_neg - 1, 1) * var_neg)) / max(n_pos + n_neg - 2, 1))
    effect = (mean_pos - mean_neg) / (pooled + 1e-12)

    channel_stats = pd.DataFrame(
        {
            "channel": np.arange(len(effect)),
            "mean_slum_patches": mean_pos,
            "mean_non_slum_patches": mean_neg,
            "diff_slum_minus_non": mean_pos - mean_neg,
            "cohen_d_patch": effect,
            "abs_cohen_d_patch": np.abs(effect),
            "tile_mean_corr_with_slum_coverage": tile_corr,
            "abs_tile_mean_corr": np.abs(tile_corr),
            "n_slum_patches": n_pos,
            "n_non_slum_patches": n_neg,
        }
    ).sort_values("abs_cohen_d_patch", ascending=False)

    channel_stats.to_csv(output_dir / "channel_stats.csv", index=False)
    channel_stats.head(50).to_csv(output_dir / "top_channels_by_patch_effect.csv", index=False)
    pd.DataFrame(tile_records).to_csv(output_dir / "tile_channel_summary.csv", index=False)
    pd.DataFrame(skipped).to_csv(output_dir / "skipped_tiles.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(effect, bins=60, color="#355c7d", alpha=0.85)
    axes[0].set_title("Patch-level channel effect sizes")
    axes[0].set_xlabel("Cohen d, slum minus non-slum")
    axes[0].set_ylabel("Channel count")
    top = channel_stats.head(20).sort_values("abs_cohen_d_patch")
    axes[1].barh(top["channel"].astype(str), top["cohen_d_patch"], color="#c06c84")
    axes[1].set_title("Top 20 channels by abs patch effect")
    axes[1].set_xlabel("Cohen d")
    plt.tight_layout()
    plt.savefig(output_dir / "channel_effect_summary.png", dpi=200, bbox_inches="tight")
    plt.close()

    corr_top = channel_stats.sort_values("abs_tile_mean_corr", ascending=False).head(20).sort_values("abs_tile_mean_corr")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(corr_top["channel"].astype(str), corr_top["tile_mean_corr_with_slum_coverage"], color="#6c5b7b")
    ax.set_title("Top tile-level channel correlations with slum coverage")
    ax.set_xlabel("Pearson correlation")
    plt.tight_layout()
    plt.savefig(output_dir / "channel_tile_correlation_summary.png", dpi=200, bbox_inches="tight")
    plt.close()

    top_channels = channel_stats.head(args.visualize_top_k)["channel"].astype(int).tolist()
    visual_df = choose_visual_tiles(df, args.max_visualizations, args.slum_tile_threshold)
    if top_channels and args.max_visualizations > 0:
        save_channel_visuals(top_channels, visual_df, feature_dir, args.feature_suffix, output_dir, args.cmap, args.alpha)

    top_table = channel_stats.head(12)[
        ["channel", "cohen_d_patch", "diff_slum_minus_non", "tile_mean_corr_with_slum_coverage"]
    ].to_string(index=False)
    summary = [
        "# Channel-wise DINO feature analysis",
        "",
        f"Tiles requested: {len(df)}",
        f"Tiles with usable feature stats: {len(tile_records)}",
        f"Sampled slum patches: {n_pos}",
        f"Sampled non-slum patches: {n_neg}",
        f"Patch limit per tile: {args.max_patches_per_tile}",
        "",
        "## Top channels by patch effect",
        "",
        "```text",
        top_table,
        "```",
        "",
        "Interpretation note: high absolute effect means a channel responds differently inside the slum mask than outside it.",
        "A high tile-level correlation is weaker evidence because it can be driven by land-cover composition or city/tile context.",
    ]
    (output_dir / "summary.md").write_text("\n".join(summary), encoding="utf-8")
    return output_dir


def main() -> None:
    parser = build_parser()
    output_dir = run(parser.parse_args())
    print(f"Done. Channel-wise outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
