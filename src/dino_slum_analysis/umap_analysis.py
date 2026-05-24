from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from tqdm import tqdm

from .paths import default_dataset_paths, load_dataset_frame, resolve_project_root
from .visualization import load_mask


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run PCA/UMAP diagnostics from cached DINO features.")
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--dataset-name", default="Mumbai_MD_2001")
    parser.add_argument("--csv-path", default=None)
    parser.add_argument("--feature-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--feature-suffix", default="")
    parser.add_argument("--limit", default="all")
    parser.add_argument("--selection", default="all", choices=["all", "head", "random", "mixed", "slum_first"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--normalize", default="l2", choices=["none", "l2"])
    parser.add_argument("--max-patches-per-tile", type=int, default=64)
    parser.add_argument("--max-total-patches", type=int, default=30000)
    parser.add_argument("--n-neighbors", type=int, default=15)
    parser.add_argument("--min-dist", type=float, default=0.1)
    return parser


def maybe_l2_normalize(x: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return x
    denom = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / denom


def load_tile_matrix(
    df: pd.DataFrame,
    feature_dir: Path,
    feature_suffix: str,
    normalize: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    tile_feats = []
    tile_slum = []
    stems = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Loading tile features"):
        stem = Path(row["x_location"]).stem
        pt_path = feature_dir / f"{stem}{feature_suffix}.pt"
        if not pt_path.exists():
            continue
        feat = torch.load(pt_path, map_location="cpu").float()
        tile_feats.append(feat.mean(dim=(1, 2)).numpy())
        tile_slum.append(float(row.get("slum_coverage", 0.0)))
        stems.append(stem)
    x = np.stack(tile_feats)
    x = maybe_l2_normalize(x, normalize)
    return x, np.asarray(tile_slum), stems


def load_patch_matrix(
    df: pd.DataFrame,
    feature_dir: Path,
    feature_suffix: str,
    max_patches_per_tile: int,
    max_total_patches: int,
    seed: int,
    normalize: str,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    patch_feats = []
    patch_labels = []
    total = 0
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Sampling patch features"):
        stem = Path(row["x_location"]).stem
        pt_path = feature_dir / f"{stem}{feature_suffix}.pt"
        if not pt_path.exists():
            continue
        feat = torch.load(pt_path, map_location="cpu").float()
        c, h, w = feat.shape
        mask = load_mask(row.get("y_location"), out_hw=(h, w))
        if mask is None:
            continue
        x = feat.permute(1, 2, 0).reshape(-1, c).numpy()
        y = mask.reshape(-1)
        n = min(max_patches_per_tile, len(y), max_total_patches - total)
        if n <= 0:
            break
        idx = rng.choice(len(y), size=n, replace=False)
        patch_feats.append(x[idx])
        patch_labels.append(y[idx])
        total += n
        if total >= max_total_patches:
            break
    x = np.concatenate(patch_feats, axis=0)
    x = maybe_l2_normalize(x, normalize)
    y = np.concatenate(patch_labels, axis=0)
    return x, y


def run(args: argparse.Namespace) -> Path:
    import umap

    project_root = resolve_project_root(args.project_root)
    csv_path, _ = default_dataset_paths(project_root, args.dataset_name)
    csv_path = Path(args.csv_path) if args.csv_path else csv_path
    feature_dir = Path(args.feature_dir) if args.feature_dir else project_root / "Code_RAs" / "Yuting" / "Output" / "features"
    output_dir = Path(args.output_dir) if args.output_dir else project_root / "Code_RAs" / "Yuting" / "Output_UMAP" / "umap"
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset_frame(csv_path, project_root, limit=args.limit, selection=args.selection, seed=args.seed)
    tile_x, tile_slum, _ = load_tile_matrix(df, feature_dir, args.feature_suffix, args.normalize)

    reducer_tile = umap.UMAP(
        n_neighbors=args.n_neighbors,
        min_dist=args.min_dist,
        metric="cosine",
        random_state=args.seed,
    )
    emb_tile = reducer_tile.fit_transform(tile_x)
    has_slum = (tile_slum > 0).astype(int)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sc = axes[0].scatter(emb_tile[:, 0], emb_tile[:, 1], c=tile_slum, cmap="RdYlGn_r", s=12, alpha=0.8, edgecolors="none")
    plt.colorbar(sc, ax=axes[0], label="slum_coverage")
    axes[0].set_title("Tile-level UMAP colored by slum coverage")
    colors = np.array(["#2ecc71", "#e74c3c"])
    axes[1].scatter(emb_tile[:, 0], emb_tile[:, 1], c=colors[has_slum], s=12, alpha=0.8, edgecolors="none")
    axes[1].legend(
        handles=[
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#2ecc71", markersize=8, label="Non-slum"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#e74c3c", markersize=8, label="Has slum"),
        ],
        loc="best",
    )
    plt.tight_layout()
    plt.savefig(output_dir / "tile_level_umap.png", dpi=200, bbox_inches="tight")
    plt.close()

    patch_x, patch_y = load_patch_matrix(
        df,
        feature_dir,
        args.feature_suffix,
        args.max_patches_per_tile,
        args.max_total_patches,
        args.seed,
        args.normalize,
    )
    reducer_patch = umap.UMAP(n_neighbors=args.n_neighbors, min_dist=0.05, metric="cosine", random_state=args.seed)
    emb_patch = reducer_patch.fit_transform(patch_x)
    fig, ax = plt.subplots(figsize=(10, 8))
    order = np.argsort(patch_y)
    patch_colors = np.where(patch_y == 1, "#e74c3c", "#2ecc71")
    ax.scatter(emb_patch[order, 0], emb_patch[order, 1], c=patch_colors[order], s=2, alpha=0.4, edgecolors="none")
    ax.set_title("Patch-level UMAP, red = slum")
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#2ecc71", markersize=8, label="Non-slum"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#e74c3c", markersize=8, label="Slum"),
        ],
        loc="best",
    )
    plt.tight_layout()
    plt.savefig(output_dir / "patch_level_umap.png", dpi=200, bbox_inches="tight")
    plt.close()

    pca = PCA(n_components=2, random_state=args.seed)
    emb_pca = pca.fit_transform(tile_x)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, emb, title in zip(
        axes,
        (emb_pca, emb_tile),
        (f"PCA 2D, var explained {pca.explained_variance_ratio_.sum():.1%}", "UMAP 2D"),
    ):
        sc = ax.scatter(emb[:, 0], emb[:, 1], c=tile_slum, cmap="RdYlGn_r", s=12, alpha=0.8, edgecolors="none")
        ax.set_title(title)
    plt.colorbar(sc, ax=axes[-1], label="slum_coverage", shrink=0.8)
    plt.tight_layout()
    plt.savefig(output_dir / "pca_vs_umap_tile.png", dpi=200, bbox_inches="tight")
    plt.close()

    metrics = {
        "n_tiles": len(tile_x),
        "n_patches": len(patch_x),
        "tile_silhouette_umap_binary": np.nan,
        "tile_silhouette_pca_binary": np.nan,
        "patch_silhouette_umap_binary": np.nan,
    }
    if len(np.unique(has_slum)) > 1:
        metrics["tile_silhouette_umap_binary"] = float(silhouette_score(emb_tile, has_slum))
        metrics["tile_silhouette_pca_binary"] = float(silhouette_score(emb_pca, has_slum))
    if len(np.unique(patch_y)) > 1:
        n_sil = min(5000, len(patch_y))
        idx = np.random.default_rng(args.seed).choice(len(patch_y), size=n_sil, replace=False)
        metrics["patch_silhouette_umap_binary"] = float(silhouette_score(emb_patch[idx], patch_y[idx]))
    pd.DataFrame([metrics]).to_csv(output_dir / "umap_metrics.csv", index=False)
    return output_dir


def main() -> None:
    parser = build_parser()
    output_dir = run(parser.parse_args())
    print(f"Done. UMAP outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()

