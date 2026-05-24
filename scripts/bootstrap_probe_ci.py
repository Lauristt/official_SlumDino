from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


METRICS = ("roc_auc", "average_precision", "balanced_accuracy")
CONTRASTS = (
    "original",
    "slum_vs_non_urban",
    "slum_vs_all_built_up",
    "slum_vs_dense_formal",
    "slum_vs_built_up_other",
)


@dataclass(frozen=True)
class PredictionSource:
    model: str
    contrast: str
    path: Path


def binary_metrics(y_true: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = y_true.astype(np.float32)
    pred = (prob >= 0.5).astype(np.float32)
    tp = float(((pred == 1) & (y == 1)).sum())
    tn = float(((pred == 0) & (y == 0)).sum())
    fp = float(((pred == 1) & (y == 0)).sum())
    fn = float(((pred == 0) & (y == 1)).sum())
    pos_recall = tp / max(tp + fn, 1.0)
    neg_recall = tn / max(tn + fp, 1.0)

    out = {
        "roc_auc": float("nan"),
        "average_precision": float("nan"),
        "balanced_accuracy": 0.5 * (pos_recall + neg_recall),
    }
    if len(np.unique(y)) > 1:
        out["roc_auc"] = float(roc_auc_score(y, prob))
        out["average_precision"] = float(average_precision_score(y, prob))
    return out


def mean_seed_metrics(predictions: pd.DataFrame) -> dict[str, float]:
    rows = []
    for _, seed_df in predictions.groupby("seed", sort=True):
        rows.append(binary_metrics(seed_df["y_true"].to_numpy(), seed_df["prob"].to_numpy()))
    if not rows:
        return {metric: float("nan") for metric in METRICS}
    return {metric: float(np.nanmean([row[metric] for row in rows])) for metric in METRICS}


def prepare_validation_predictions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"split", "seed", "y_true", "prob"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")

    val = df[df["split"] == "val"].copy()
    if val.empty:
        raise ValueError(f"{path} has no validation predictions.")

    if "csv_row" in val.columns:
        val["tile_id"] = val["csv_row"].astype(int)
    elif "local_row" in val.columns:
        val["tile_id"] = val["local_row"].astype(int)
    else:
        raise ValueError(f"{path} must contain either csv_row or local_row.")

    val["seed"] = val["seed"].astype(int)
    val["y_true"] = val["y_true"].astype(float)
    val["prob"] = val["prob"].astype(float)
    val = val.drop_duplicates(["seed", "tile_id"], keep="first")
    return val


def bootstrap_mean_seed_metrics(
    predictions: pd.DataFrame,
    n_boot: int,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    rng = np.random.default_rng(seed)
    tile_labels = predictions[["tile_id", "y_true"]].drop_duplicates("tile_id")
    pos_ids = tile_labels.loc[tile_labels["y_true"] > 0.5, "tile_id"].to_numpy()
    neg_ids = tile_labels.loc[tile_labels["y_true"] <= 0.5, "tile_id"].to_numpy()
    if len(pos_ids) == 0 or len(neg_ids) == 0:
        raise ValueError("Bootstrap requires at least one positive and one negative validation tile.")

    by_seed = {}
    for seed_value, seed_df in predictions.groupby("seed", sort=True):
        by_seed[int(seed_value)] = seed_df.set_index("tile_id", drop=False).sort_index()

    boot_values = {metric: np.empty(n_boot, dtype=np.float64) for metric in METRICS}
    for i in range(n_boot):
        sampled_pos = rng.choice(pos_ids, size=len(pos_ids), replace=True)
        sampled_neg = rng.choice(neg_ids, size=len(neg_ids), replace=True)
        sampled_ids = np.concatenate([sampled_pos, sampled_neg])
        rng.shuffle(sampled_ids)

        rows = []
        for seed_df in by_seed.values():
            sampled = seed_df.loc[sampled_ids]
            rows.append(binary_metrics(sampled["y_true"].to_numpy(), sampled["prob"].to_numpy()))
        for metric in METRICS:
            boot_values[metric][i] = float(np.nanmean([row[metric] for row in rows]))

    counts = {
        "n_val": int(len(tile_labels)),
        "n_pos": int(len(pos_ids)),
        "n_neg": int(len(neg_ids)),
        "n_seeds": int(len(by_seed)),
    }
    return boot_values, counts


def summarize_source(source: PredictionSource, n_boot: int, seed: int, ci: float) -> tuple[list[dict[str, object]], dict[str, object]]:
    predictions = prepare_validation_predictions(source.path)
    point = mean_seed_metrics(predictions)
    boot_values, counts = bootstrap_mean_seed_metrics(predictions, n_boot=n_boot, seed=seed)
    alpha = (1.0 - ci) / 2.0

    long_rows = []
    wide_row: dict[str, object] = {
        "model": source.model,
        "contrast": source.contrast,
        **counts,
        "n_boot": int(n_boot),
        "ci": float(ci),
        "source_path": str(source.path),
    }
    for metric in METRICS:
        values = boot_values[metric]
        ci_low = float(np.nanquantile(values, alpha))
        ci_high = float(np.nanquantile(values, 1.0 - alpha))
        boot_mean = float(np.nanmean(values))
        row = {
            "model": source.model,
            "contrast": source.contrast,
            "metric": metric,
            "point_estimate": float(point[metric]),
            "boot_mean": boot_mean,
            "ci_low": ci_low,
            "ci_high": ci_high,
            **counts,
            "n_boot": int(n_boot),
            "ci": float(ci),
            "source_path": str(source.path),
        }
        long_rows.append(row)
        wide_row[metric] = float(point[metric])
        wide_row[f"{metric}_ci_low"] = ci_low
        wide_row[f"{metric}_ci_high"] = ci_high
        wide_row[f"{metric}_with_ci"] = f"{point[metric]:.3f} [{ci_low:.3f}, {ci_high:.3f}]"
    return long_rows, wide_row


def default_sources(args: argparse.Namespace) -> list[PredictionSource]:
    dino_original = Path(args.dino_original)
    dino_hardneg = Path(args.dino_hardneg)
    resnet_root = Path(args.resnet_root)

    sources = [
        PredictionSource("DINOv3-satellite", "original", dino_original / "final" / "probe_predictions.csv"),
        PredictionSource("ResNet50-ImageNet", "original", resnet_root / "original" / "final" / "probe_predictions.csv"),
    ]
    for contrast in CONTRASTS:
        if contrast == "original":
            continue
        sources.extend(
            [
                PredictionSource(
                    "DINOv3-satellite",
                    contrast,
                    dino_hardneg / contrast / "final" / "probe_predictions.csv",
                ),
                PredictionSource(
                    "ResNet50-ImageNet",
                    contrast,
                    resnet_root / "hard_negatives" / contrast / "final" / "probe_predictions.csv",
                ),
            ]
        )
    return sources


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Bootstrap validation confidence intervals for weak-supervision probe metrics."
    )
    parser.add_argument("--dino-original", default="Rounds/outputs/weak_supervision_mumbai")
    parser.add_argument("--dino-hardneg", default="Rounds/outputs/hard_negatives")
    parser.add_argument("--resnet-root", default="Rounds/outputs/baselines/resnet50_imagenet")
    parser.add_argument("--output", default="Rounds/outputs/baselines/bootstrap_ci_summary.csv")
    parser.add_argument("--wide-output", default="Rounds/outputs/baselines/bootstrap_ci_summary_wide.csv")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--ci", type=float, default=0.95)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if any expected prediction file is missing. By default missing files are skipped.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.n_boot <= 0:
        raise ValueError("--n-boot must be positive.")
    if not 0.0 < args.ci < 1.0:
        raise ValueError("--ci must be between 0 and 1.")

    long_rows = []
    wide_rows = []
    missing = []
    for source in default_sources(args):
        if not source.path.exists():
            missing.append(source)
            continue
        rows, wide_row = summarize_source(source, n_boot=args.n_boot, seed=args.seed, ci=args.ci)
        long_rows.extend(rows)
        wide_rows.append(wide_row)

    if missing:
        print("Missing prediction files:")
        for source in missing:
            print(f"  {source.model} {source.contrast}: {source.path}")
        if args.strict:
            raise RuntimeError("Missing prediction files and --strict was set.")

    if not long_rows:
        raise RuntimeError(
            "No probe_predictions.csv files found. Rerun the weak-supervision probes after pulling this update."
        )

    output = Path(args.output)
    wide_output = Path(args.wide_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    wide_output.parent.mkdir(parents=True, exist_ok=True)

    long_df = pd.DataFrame(long_rows)
    wide_df = pd.DataFrame(wide_rows)
    long_df.to_csv(output, index=False)
    wide_df.to_csv(wide_output, index=False)

    print(wide_df.to_string(index=False))
    print(f"\nSaved long CI table: {output}")
    print(f"Saved wide CI table: {wide_output}")


if __name__ == "__main__":
    main()
