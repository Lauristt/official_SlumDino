from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


CONTRASTS = [
    ("original", "original"),
    ("slum_vs_non_urban", "hard_negatives/slum_vs_non_urban"),
    ("slum_vs_all_built_up", "hard_negatives/slum_vs_all_built_up"),
    ("slum_vs_dense_formal", "hard_negatives/slum_vs_dense_formal"),
    ("slum_vs_built_up_other", "hard_negatives/slum_vs_built_up_other"),
]


def load_layer_summary(model_name: str, root: Path, contrast_label: str, relative_path: str) -> dict[str, object] | None:
    path = root / relative_path / "layer_summary.csv"
    if not path.exists():
        return None
    row = pd.read_csv(path).iloc[0].to_dict()
    return {
        "model": model_name,
        "contrast": contrast_label,
        "n_features_loaded": int(row.get("n_features_loaded", 0)),
        "feature_dim": int(row.get("feature_dim", 0)),
        "train_n": int(row.get("train_n", 0)),
        "val_n": int(row.get("val_n", 0)),
        "train_pos": int(row.get("train_pos", 0)),
        "train_neg": int(row.get("train_neg", 0)),
        "top_k": int(row.get("top_k", 0)),
        "best_filter_feature": int(row.get("best_filter_feature", -1)),
        "best_filter_score": float(row.get("best_filter_score", float("nan"))),
        "val_mean_roc_auc": float(row.get("val_mean_roc_auc", float("nan"))),
        "val_mean_average_precision": float(row.get("val_mean_average_precision", float("nan"))),
        "val_mean_balanced_accuracy": float(row.get("val_mean_balanced_accuracy", float("nan"))),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize DINOv3-vs-ResNet50 probe comparison tables.")
    parser.add_argument("--dino-original", default="Rounds/outputs/weak_supervision_mumbai")
    parser.add_argument("--dino-hardneg", default="Rounds/outputs/hard_negatives")
    parser.add_argument("--resnet-root", default="Rounds/outputs/baselines/resnet50_imagenet")
    parser.add_argument("--output", default="Rounds/outputs/baselines/dino_vs_resnet50_comparison.csv")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dino_original = Path(args.dino_original)
    dino_hardneg = Path(args.dino_hardneg)
    resnet_root = Path(args.resnet_root)

    rows = []
    for contrast, relative in CONTRASTS:
        if contrast == "original":
            dino_row = load_layer_summary("DINOv3-satellite", dino_original.parent, "original", dino_original.name)
        else:
            dino_row = load_layer_summary("DINOv3-satellite", dino_hardneg.parent, contrast, f"{dino_hardneg.name}/{contrast}")
        if dino_row:
            rows.append(dino_row)

        resnet_row = load_layer_summary("ResNet50-ImageNet", resnet_root, contrast, relative)
        if resnet_row:
            rows.append(resnet_row)

    if not rows:
        raise RuntimeError("No layer_summary.csv files found. Check the output directories.")

    out = pd.DataFrame(rows)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output, index=False)
    print(out.to_string(index=False))
    print(f"\nSaved: {output}")


if __name__ == "__main__":
    main()
