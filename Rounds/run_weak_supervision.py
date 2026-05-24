from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd

from .filter_metrics import compute_filter_scores, select_top_features
from .probes import train_logistic_probe
from .weak_supervision_utils import (
    apply_overrides,
    choose_backend,
    labels_from_frame,
    layer_specs_from_config,
    load_layer_matrix,
    load_yaml,
    prepare_dataframe,
    remap_split_indices,
    resolve_feature_dir,
    resolve_output_dir,
    standardize_from_train,
    write_json,
    pooled_feature_metadata,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Weak-supervision round: filter feature selection + top-k probes.")
    parser.add_argument("--config", required=True, help="YAML config path.")
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--feature-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--layers", default=None, help="Comma-separated layer names or 'auto'. Example: final,layer06,layer12")
    parser.add_argument("--limit", default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--metric", default=None)
    parser.add_argument("--filter-backend", default=None, choices=["auto", "cpu", "gpu"])
    parser.add_argument("--probe-backend", default=None, choices=["auto", "cpu", "gpu"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--skip-probe", action="store_true")
    parser.add_argument("--filter-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="Override config with dotted.key=value.")
    return parser


def apply_cli_overrides(config: dict, args: argparse.Namespace) -> dict:
    config = copy.deepcopy(config)
    if args.project_root:
        config["project_root"] = args.project_root
    if args.feature_dir:
        config.setdefault("features", {})["feature_dir"] = args.feature_dir
    if args.output_dir:
        config.setdefault("run", {})["output_dir"] = args.output_dir
    if args.limit is not None:
        config.setdefault("run", {})["limit"] = args.limit
    if args.top_k is not None:
        config.setdefault("selection", {})["top_k"] = args.top_k
    if args.metric:
        config.setdefault("selection", {})["metric"] = args.metric
    if args.filter_backend:
        config.setdefault("selection", {})["backend"] = args.filter_backend
    if args.probe_backend:
        config.setdefault("probe", {})["backend"] = args.probe_backend
    if args.epochs is not None:
        config.setdefault("probe", {})["epochs"] = args.epochs
    if args.skip_probe or args.filter_only:
        config.setdefault("probe", {})["enabled"] = False
    if args.layers:
        if args.layers.lower() == "auto":
            config.setdefault("features", {})["layers"] = "auto"
        else:
            config.setdefault("features", {})["layers"] = [
                {"name": item.strip(), "suffix": "" if item.strip() == "final" else f"_{item.strip()}"}
                for item in args.layers.split(",")
                if item.strip()
            ]
    return apply_overrides(config, args.overrides)


def run_round(config: dict, dry_run: bool = False) -> Path:
    project_root, df, global_splits = prepare_dataframe(config)
    feature_dir = resolve_feature_dir(config, project_root)
    output_dir = resolve_output_dir(config, project_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_cfg = config.get("dataset", {})
    feature_cfg = config.get("features", {})
    selection_cfg = config.get("selection", {})
    probe_cfg = config.get("probe", {})

    layers = layer_specs_from_config(config, feature_dir)
    selection_backend = choose_backend(selection_cfg.get("backend", "cpu"))
    probe_backend = choose_backend(probe_cfg.get("backend", "cpu")) if probe_cfg.get("enabled", True) else "disabled"

    manifest = {
        "project_root": str(project_root),
        "feature_dir": str(feature_dir),
        "output_dir": str(output_dir),
        "layers": [layer.__dict__ for layer in layers],
        "n_rows_after_limit": len(df),
        "global_split_sizes": {key: int(len(value)) for key, value in global_splits.items()},
        "selection_backend": selection_backend,
        "probe_backend": probe_backend,
        "config": config,
    }
    write_json(output_dir / "run_manifest.json", manifest)
    if dry_run:
        print(f"Dry run manifest written to {output_dir / 'run_manifest.json'}")
        return output_dir

    label_column = dataset_cfg.get("label_column", "slum_coverage")
    threshold = float(dataset_cfg.get("label_threshold", 0.0))
    y_all, y_cont_all = labels_from_frame(df, label_column=label_column, threshold=threshold)

    layer_summary_rows = []
    all_probe_metrics = []
    all_coef_rows = []
    all_prediction_rows = []

    for layer in layers:
        layer_dir = output_dir / layer.name
        layer_dir.mkdir(parents=True, exist_ok=True)

        pooling = feature_cfg.get("pooling", "topk_mean")
        x, row_indices, stems = load_layer_matrix(
            df,
            feature_dir,
            layer,
            pooling=pooling,
            topk_fraction=float(feature_cfg.get("topk_fraction", 0.1)),
            topk_patches=feature_cfg.get("topk_patches"),
        )
        y = y_all[row_indices]
        y_cont = y_cont_all[row_indices]
        local_splits = remap_split_indices(global_splits, row_indices)
        if len(local_splits["train"]) == 0:
            raise RuntimeError(f"Layer {layer.name} has no training features after matching cached files.")

        if selection_cfg.get("standardize_before_scoring", False):
            x_for_score, _, _ = standardize_from_train(x, local_splits["train"])
        else:
            x_for_score = x

        train_idx = local_splits["train"]
        score_df = compute_filter_scores(
            x_train=x_for_score[train_idx],
            y_train=y[train_idx],
            y_cont_train=y_cont[train_idx],
            backend=selection_backend,
        )
        score_df.insert(0, "layer", layer.name)
        metadata_df = pooled_feature_metadata(x.shape[1], pooling=pooling)
        score_df = score_df.merge(metadata_df, on="feature", how="left")
        score_df.to_csv(layer_dir / "filter_scores.csv", index=False)

        top_k = int(selection_cfg.get("top_k", 20))
        metric = selection_cfg.get("metric", "fisher")
        selected_df = select_top_features(score_df, metric=metric, top_k=top_k)
        selected_features = selected_df["feature"].to_numpy(dtype=int)
        selected_df.to_csv(layer_dir / "selected_features.csv", index=False)

        pd.DataFrame({"local_row": np.arange(len(row_indices)), "csv_row": row_indices, "stem": stems}).to_csv(
            layer_dir / "feature_rows.csv", index=False
        )

        layer_summary = {
            "layer": layer.name,
            "suffix": layer.suffix,
            "n_features_loaded": int(len(row_indices)),
            "feature_dim": int(x.shape[1]),
            "pooling": pooling,
            "topk_fraction": float(feature_cfg.get("topk_fraction", 0.1)),
            "topk_patches": feature_cfg.get("topk_patches"),
            "train_n": int(len(local_splits["train"])),
            "val_n": int(len(local_splits["val"])),
            "test_n": int(len(local_splits["test"])),
            "train_pos": int(y[local_splits["train"]].sum()),
            "train_neg": int(len(local_splits["train"]) - y[local_splits["train"]].sum()),
            "top_k": top_k,
            "selection_metric": metric,
            "best_filter_feature": int(selected_features[0]) if len(selected_features) else -1,
            "best_filter_score": float(selected_df.iloc[0][metric if metric in selected_df.columns else "fisher"]) if len(selected_df) else float("nan"),
        }

        if probe_cfg.get("enabled", True):
            probe_metrics_for_layer = []
            coef_rows_for_layer = []
            prediction_rows_for_layer = []
            for seed in probe_cfg.get("seeds", [0]):
                metrics_df, coef_df, predictions_df = train_logistic_probe(
                    x=x,
                    y=y,
                    splits=local_splits,
                    selected_features=selected_features,
                    backend=probe_backend,
                    epochs=int(probe_cfg.get("epochs", 10)),
                    batch_size=int(probe_cfg.get("batch_size", 64)),
                    lr=float(probe_cfg.get("lr", 0.05)),
                    weight_decay=float(probe_cfg.get("weight_decay", 0.001)),
                    seed=int(seed),
                    class_weight=probe_cfg.get("class_weight", "balanced"),
                    standardize=bool(probe_cfg.get("standardize", True)),
                )
                metrics_df.insert(0, "layer", layer.name)
                coef_df.insert(0, "layer", layer.name)
                coef_df.insert(1, "seed", int(seed))
                predictions_df.insert(0, "layer", layer.name)
                predictions_df["csv_row"] = predictions_df["local_row"].map(lambda value: int(row_indices[int(value)]))
                predictions_df["stem"] = predictions_df["local_row"].map(lambda value: stems[int(value)])
                predictions_df["y_continuous"] = predictions_df["local_row"].map(lambda value: float(y_cont[int(value)]))
                probe_metrics_for_layer.append(metrics_df)
                coef_rows_for_layer.append(coef_df)
                prediction_rows_for_layer.append(predictions_df)

            layer_metrics = pd.concat(probe_metrics_for_layer, ignore_index=True)
            layer_coefs = pd.concat(coef_rows_for_layer, ignore_index=True)
            layer_predictions = pd.concat(prediction_rows_for_layer, ignore_index=True)
            layer_metrics.to_csv(layer_dir / "probe_metrics.csv", index=False)
            layer_coefs.to_csv(layer_dir / "probe_coefficients.csv", index=False)
            layer_predictions.to_csv(layer_dir / "probe_predictions.csv", index=False)
            all_probe_metrics.append(layer_metrics)
            all_coef_rows.append(layer_coefs)
            all_prediction_rows.append(layer_predictions)

            val_rows = layer_metrics[layer_metrics["split"] == "val"]
            if not val_rows.empty:
                layer_summary["val_mean_roc_auc"] = float(val_rows["roc_auc"].mean())
                layer_summary["val_mean_average_precision"] = float(val_rows["average_precision"].mean())
                layer_summary["val_mean_balanced_accuracy"] = float(val_rows["balanced_accuracy"].mean())

        layer_summary_rows.append(layer_summary)

    summary_df = pd.DataFrame(layer_summary_rows)
    summary_df.to_csv(output_dir / "layer_summary.csv", index=False)
    if all_probe_metrics:
        pd.concat(all_probe_metrics, ignore_index=True).to_csv(output_dir / "probe_metrics_all_layers.csv", index=False)
    if all_coef_rows:
        pd.concat(all_coef_rows, ignore_index=True).to_csv(output_dir / "probe_coefficients_all_layers.csv", index=False)
    if all_prediction_rows:
        pd.concat(all_prediction_rows, ignore_index=True).to_csv(output_dir / "probe_predictions_all_layers.csv", index=False)

    readme_lines = [
        "# Weak Supervision Round",
        "",
        f"Rows after limit: {len(df)}",
        f"Feature dir: `{feature_dir}`",
        f"Selection backend: `{selection_backend}`",
        f"Probe backend: `{probe_backend}`",
        f"Top-k dimensions per layer: {selection_cfg.get('top_k', 20)}",
        f"Spatial pooling: `{feature_cfg.get('pooling', 'topk_mean')}`",
        f"Probe epochs: {probe_cfg.get('epochs', 10)}",
        "",
        "## Outputs",
        "",
        "- `layer_summary.csv`: per-layer filter/probe summary.",
        "- `<layer>/filter_scores.csv`: static filter scores for all dimensions.",
        "- `<layer>/selected_features.csv`: selected top-k dimensions.",
        "- `<layer>/probe_metrics.csv`: seed-wise probe metrics.",
        "- `<layer>/probe_coefficients.csv`: learned top-k probe weights.",
        "- `<layer>/probe_predictions.csv`: per-tile probe scores for bootstrap confidence intervals.",
    ]
    (output_dir / "README.md").write_text("\n".join(readme_lines), encoding="utf-8")
    return output_dir


def main() -> None:
    args = build_parser().parse_args()
    config = load_yaml(args.config)
    config = apply_cli_overrides(config, args)
    output_dir = run_round(config, dry_run=args.dry_run)
    print(f"Round outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
