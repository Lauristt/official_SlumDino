from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from dino_slum_analysis.sae import ReLUSparseAutoencoder, sae_loss, save_sae_checkpoint
from dino_slum_analysis.sae_analysis import (
    choose_latents_for_visualization,
    evaluate_sae_latents,
    find_top_latent_examples,
    save_top_latent_overlays,
)
from dino_slum_analysis.sae_data import (
    build_feature_records,
    compute_token_stats,
    layer_shape_summary,
    parse_optional_int,
    parse_split_names,
    select_records_by_split,
    iter_token_batches,
    load_feature_chw,
    token_batches_for_feature,
)

from .filter_metrics import compute_filter_scores, select_top_features
from .probes import train_logistic_probe
from .weak_supervision_utils import (
    apply_overrides,
    choose_backend,
    layer_specs_from_config,
    load_yaml,
    pool_feature_map,
    prepare_dataframe,
    resolve_feature_dir,
    resolve_output_dir,
    set_seed,
    write_json,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train patch-level SAEs on cached DINOv3 satellite features.")
    parser.add_argument("--config", required=True, help="YAML config path.")
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--feature-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--layers", default=None, help="Comma-separated layer names or 'auto'.")
    parser.add_argument("--limit", default=None)
    parser.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--latent-dim", type=int, default=None)
    parser.add_argument("--l1-coef", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--skip-analysis", action="store_true")
    parser.add_argument("--skip-visuals", action="store_true")
    parser.add_argument("--enable-probe", action="store_true")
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
    if args.device:
        config.setdefault("sae", {})["device"] = args.device
    if args.epochs is not None:
        config.setdefault("sae", {})["epochs"] = args.epochs
    if args.latent_dim is not None:
        config.setdefault("sae", {})["latent_dim"] = args.latent_dim
    if args.l1_coef is not None:
        config.setdefault("sae", {})["l1_coef"] = args.l1_coef
    if args.batch_size is not None:
        config.setdefault("sae", {})["batch_size"] = args.batch_size
    if args.skip_analysis:
        config.setdefault("analysis", {})["enabled"] = False
    if args.skip_visuals:
        config.setdefault("visualization", {})["enabled"] = False
    if args.enable_probe:
        config.setdefault("probe", {})["enabled"] = True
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


def resolve_device(requested: str) -> str:
    requested = requested.lower()
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for SAE training but is not available.")
    if requested not in {"cpu", "cuda"}:
        raise ValueError(f"Unknown device: {requested}")
    return requested


def train_sae_for_layer(
    records: list,
    layer_dir: Path,
    config: dict,
    device: str,
    seed: int,
) -> tuple[ReLUSparseAutoencoder, torch.Tensor, torch.Tensor, pd.DataFrame, dict]:
    sae_cfg = config.get("sae", {})
    layer_dir.mkdir(parents=True, exist_ok=True)

    patches_per_tile = parse_optional_int(sae_cfg.get("patches_per_tile", "all"))
    max_train_tokens = parse_optional_int(sae_cfg.get("max_train_tokens", "all"))
    batch_size = int(sae_cfg.get("batch_size", 8192))
    epochs = int(sae_cfg.get("epochs", 10))
    latent_dim = int(sae_cfg.get("latent_dim", 4096))
    lr = float(sae_cfg.get("lr", 0.001))
    weight_decay = float(sae_cfg.get("weight_decay", 0.0))
    l1_coef = float(sae_cfg.get("l1_coef", 0.001))
    shuffle_records = bool(sae_cfg.get("shuffle_records", True))
    shuffle_patches = bool(sae_cfg.get("shuffle_patches", True))

    mean, std, stats_summary = compute_token_stats(
        records,
        patches_per_tile=patches_per_tile,
        max_tokens=max_train_tokens,
        seed=seed,
        desc=f"{layer_dir.name}: computing SAE standardization stats",
    )
    input_dim = int(mean.numel())
    model = ReLUSparseAutoencoder(input_dim=input_dim, latent_dim=latent_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_log = []
    total_tokens = int(stats_summary["n_tokens"])
    mean_cpu = mean.cpu()
    std_cpu = std.cpu()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_mse = 0.0
        running_l1 = 0.0
        seen = 0
        pbar = tqdm(total=total_tokens, desc=f"{layer_dir.name}: SAE epoch {epoch}/{epochs}", unit="tok")
        for batch in iter_token_batches(
            records,
            batch_size=batch_size,
            mean=mean_cpu,
            std=std_cpu,
            patches_per_tile=patches_per_tile,
            max_tokens=max_train_tokens,
            shuffle_records=shuffle_records,
            shuffle_patches=shuffle_patches,
            seed=seed + epoch,
        ):
            xb = batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            x_hat, z = model(xb)
            losses = sae_loss(xb, x_hat, z, l1_coef=l1_coef)
            losses["loss"].backward()
            optimizer.step()
            n = int(len(xb))
            seen += n
            running_loss += float(losses["loss"].detach().cpu()) * n
            running_mse += float(losses["mse"].detach().cpu()) * n
            running_l1 += float(losses["l1"].detach().cpu()) * n
            pbar.update(n)
        pbar.close()
        train_log.append(
            {
                "epoch": epoch,
                "n_tokens": int(seen),
                "loss": running_loss / max(seen, 1),
                "mse": running_mse / max(seen, 1),
                "l1": running_l1 / max(seen, 1),
                "lr": lr,
            }
        )

    log_df = pd.DataFrame(train_log)
    log_df.to_csv(layer_dir / "train_log.csv", index=False)
    write_json(layer_dir / "token_stats.json", stats_summary)
    save_sae_checkpoint(
        layer_dir / "checkpoints" / "sae.pt",
        model=model,
        mean=mean,
        std=std,
        config=config,
        metadata={"token_stats": stats_summary},
    )
    return model, mean, std, log_df, stats_summary


def build_sae_tile_matrix(
    records: list,
    model: ReLUSparseAutoencoder,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: str,
    batch_size: int,
    pooling: str,
    topk_fraction: float,
    topk_patches: int | None,
) -> tuple[np.ndarray, list[int]]:
    vectors = []
    row_indices = []
    model = model.to(device).eval()
    with torch.no_grad():
        for record in tqdm(records, desc="Building SAE tile matrix"):
            feature = load_feature_chw(record.feature_path)
            _, h, w = feature.shape
            z_chunks = []
            for batch in token_batches_for_feature(feature, mean.cpu(), std.cpu(), batch_size=batch_size):
                z = model.encode(batch.to(device, non_blocking=True)).detach().cpu()
                z_chunks.append(z)
            z_map = torch.cat(z_chunks, dim=0).T.reshape(model.latent_dim, h, w)
            vector = pool_feature_map(
                z_map,
                pooling=pooling,
                topk_fraction=topk_fraction,
                topk_patches=topk_patches,
            ).numpy()
            vectors.append(vector)
            row_indices.append(record.csv_row)
    if not vectors:
        raise RuntimeError("No SAE tile vectors were computed.")
    return np.stack(vectors), row_indices


def run_optional_probe(
    layer_dir: Path,
    records: list,
    model: ReLUSparseAutoencoder,
    mean: torch.Tensor,
    std: torch.Tensor,
    config: dict,
    global_splits: dict[str, np.ndarray],
    device: str,
) -> None:
    probe_cfg = config.get("probe", {})
    if not probe_cfg.get("enabled", False):
        return
    dataset_cfg = config.get("dataset", {})
    pooling = probe_cfg.get("pooling", "topk_mean")
    x, row_indices = build_sae_tile_matrix(
        records=records,
        model=model,
        mean=mean,
        std=std,
        device=device,
        batch_size=int(probe_cfg.get("encode_batch_size", config.get("analysis", {}).get("batch_size", 8192))),
        pooling=pooling,
        topk_fraction=float(probe_cfg.get("topk_fraction", 0.1)),
        topk_patches=parse_optional_int(probe_cfg.get("topk_patches")),
    )
    y = np.asarray([(records[i].slum_coverage > float(dataset_cfg.get("label_threshold", 0.0))) for i in range(len(records))], dtype=np.float32)
    y_cont = np.asarray([records[i].slum_coverage for i in range(len(records))], dtype=np.float32)
    row_to_local = {row_idx: local_idx for local_idx, row_idx in enumerate(row_indices)}
    splits = {
        split_name: np.asarray([row_to_local[int(i)] for i in idxs if int(i) in row_to_local], dtype=int)
        for split_name, idxs in global_splits.items()
    }
    train_idx = splits.get("train", np.array([], dtype=int))
    if len(train_idx) == 0:
        return

    backend = choose_backend(probe_cfg.get("filter_backend", "cpu"))
    score_df = compute_filter_scores(
        x_train=x[train_idx],
        y_train=y[train_idx],
        y_cont_train=y_cont[train_idx],
        backend=backend,
    )
    top_k = int(probe_cfg.get("top_k", 20))
    metric = probe_cfg.get("metric", "fisher")
    selected = select_top_features(score_df, metric=metric, top_k=top_k)
    selected_features = selected["feature"].to_numpy(dtype=int)

    probe_backend = choose_backend(probe_cfg.get("backend", "cpu"))
    metrics = []
    coefs = []
    predictions = []
    for seed in probe_cfg.get("seeds", [0]):
        metrics_df, coef_df, predictions_df = train_logistic_probe(
            x=x,
            y=y,
            splits=splits,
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
        metrics.append(metrics_df)
        coef_df.insert(0, "seed", int(seed))
        coefs.append(coef_df)
        predictions_df["csv_row"] = predictions_df["local_row"].map(lambda value: int(row_indices[int(value)]))
        predictions_df["stem"] = predictions_df["local_row"].map(lambda value: records[int(value)].stem)
        predictions_df["y_continuous"] = predictions_df["local_row"].map(lambda value: float(y_cont[int(value)]))
        predictions.append(predictions_df)

    probe_dir = layer_dir / "sae_probe"
    probe_dir.mkdir(parents=True, exist_ok=True)
    score_df.to_csv(probe_dir / "filter_scores.csv", index=False)
    selected.to_csv(probe_dir / "selected_latents.csv", index=False)
    pd.concat(metrics, ignore_index=True).to_csv(probe_dir / "probe_metrics.csv", index=False)
    pd.concat(coefs, ignore_index=True).to_csv(probe_dir / "probe_coefficients.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(probe_dir / "probe_predictions.csv", index=False)


def run_round(config: dict, dry_run: bool = False) -> Path:
    project_root, df, global_splits = prepare_dataframe(config)
    feature_dir = resolve_feature_dir(config, project_root)
    output_dir = resolve_output_dir(config, project_root)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset_cfg = config.get("dataset", {})
    sae_cfg = config.get("sae", {})
    analysis_cfg = config.get("analysis", {})
    vis_cfg = config.get("visualization", {})
    run_cfg = config.get("run", {})
    seed = int(run_cfg.get("seed", 42))
    set_seed(seed)
    device = resolve_device(sae_cfg.get("device", "auto"))
    layers = layer_specs_from_config(config, feature_dir)

    manifest = {
        "project_root": str(project_root),
        "feature_dir": str(feature_dir),
        "output_dir": str(output_dir),
        "layers": [layer.__dict__ for layer in layers],
        "device": device,
        "n_rows_after_limit": int(len(df)),
        "global_split_sizes": {key: int(len(value)) for key, value in global_splits.items()},
        "config": config,
    }
    write_json(output_dir / "run_manifest.json", manifest)

    all_summaries = []
    for layer in layers:
        layer_dir = output_dir / layer.name
        layer_dir.mkdir(parents=True, exist_ok=True)
        records, skipped = build_feature_records(
            df=df,
            splits=global_splits,
            feature_dir=feature_dir,
            layer_name=layer.name,
            layer_suffix=layer.suffix,
            label_column=dataset_cfg.get("label_column", "slum_coverage"),
        )
        skipped.to_csv(layer_dir / "skipped_features.csv", index=False)
        pd.DataFrame([record.__dict__ for record in records]).to_csv(layer_dir / "feature_records.csv", index=False)
        train_records = select_records_by_split(records, parse_split_names(sae_cfg.get("train_splits", ["all"])))
        eval_records = select_records_by_split(records, parse_split_names(analysis_cfg.get("eval_splits", ["all"])))
        shape_summary = layer_shape_summary(records)
        layer_summary = {
            "layer": layer.name,
            "suffix": layer.suffix,
            "n_feature_tiles": int(len(records)),
            "n_train_tiles": int(len(train_records)),
            "n_eval_tiles": int(len(eval_records)),
            **shape_summary,
        }
        if dry_run:
            layer_summary["status"] = "dry_run"
            all_summaries.append(layer_summary)
            continue
        if not train_records:
            raise RuntimeError(f"No SAE training records found for layer {layer.name}.")

        model, mean, std, log_df, stats_summary = train_sae_for_layer(
            records=train_records,
            layer_dir=layer_dir,
            config=config,
            device=device,
            seed=seed,
        )
        layer_summary.update(
            {
                "train_tokens": int(stats_summary["n_tokens"]),
                "final_loss": float(log_df["loss"].iloc[-1]),
                "final_mse": float(log_df["mse"].iloc[-1]),
                "final_l1": float(log_df["l1"].iloc[-1]),
            }
        )

        primary_metrics = None
        if analysis_cfg.get("enabled", True):
            metrics, eval_summary = evaluate_sae_latents(
                model=model,
                records=eval_records,
                mean=mean,
                std=std,
                device=device,
                batch_size=int(analysis_cfg.get("batch_size", sae_cfg.get("batch_size", 8192))),
                slum_patch_threshold=float(analysis_cfg.get("slum_patch_threshold", 0.0)),
                activation_threshold=float(analysis_cfg.get("activation_threshold", 0.0)),
                hist_bins=int(analysis_cfg.get("hist_bins", 256)),
                latent_chunk_size=int(analysis_cfg.get("latent_chunk_size", 256)),
                max_eval_tokens=parse_optional_int(analysis_cfg.get("max_eval_tokens", "all")),
                desc_prefix=f"{layer.name}",
            )
            metrics.to_csv(layer_dir / "latent_metrics.csv", index=False)
            metrics.sort_values("enrichment_ratio", ascending=False).head(50).to_csv(
                layer_dir / "top_latents_by_slum_enrichment.csv", index=False
            )
            metrics.sort_values("roc_auc", ascending=False).head(50).to_csv(
                layer_dir / "top_latents_by_patch_auc.csv", index=False
            )
            metrics.sort_values("average_precision", ascending=False).head(50).to_csv(
                layer_dir / "top_latents_by_average_precision.csv", index=False
            )
            write_json(layer_dir / "eval_summary.json", eval_summary)
            primary_metrics = metrics
            layer_summary.update(
                {
                    "eval_patches": int(eval_summary["n_eval_patches"]),
                    "eval_slum_patch_prevalence": float(eval_summary["slum_patch_prevalence"]),
                    "best_roc_auc": float(metrics["roc_auc"].max()),
                    "best_average_precision": float(metrics["average_precision"].max()),
                    "best_enrichment_ratio": float(metrics["enrichment_ratio"].replace([np.inf, -np.inf], np.nan).max()),
                }
            )

        if vis_cfg.get("enabled", True) and primary_metrics is not None:
            top_latents = choose_latents_for_visualization(primary_metrics, top_k=int(vis_cfg.get("top_latents", 12)))
            examples = find_top_latent_examples(
                model=model,
                records=eval_records,
                latents=top_latents,
                mean=mean,
                std=std,
                device=device,
                batch_size=int(vis_cfg.get("batch_size", analysis_cfg.get("batch_size", sae_cfg.get("batch_size", 8192)))),
                slum_patch_threshold=float(analysis_cfg.get("slum_patch_threshold", 0.0)),
                examples_per_latent=int(vis_cfg.get("examples_per_latent", 8)),
                desc=f"{layer.name}: top latent examples",
            )
            top_examples_df = save_top_latent_overlays(
                model=model,
                records=eval_records,
                latents=top_latents,
                examples=examples,
                mean=mean,
                std=std,
                output_dir=layer_dir / "top_examples",
                device=device,
                batch_size=int(vis_cfg.get("batch_size", analysis_cfg.get("batch_size", sae_cfg.get("batch_size", 8192)))),
                cmap=vis_cfg.get("cmap", "magma"),
                alpha=float(vis_cfg.get("alpha", 0.45)),
            )
            top_examples_df.to_csv(layer_dir / "top_examples" / "top_examples.csv", index=False)
            layer_summary["visualized_latents"] = ",".join(str(x) for x in top_latents)

        run_optional_probe(
            layer_dir=layer_dir,
            records=records,
            model=model,
            mean=mean,
            std=std,
            config=config,
            global_splits=global_splits,
            device=device,
        )
        all_summaries.append(layer_summary)

    summary_df = pd.DataFrame(all_summaries)
    summary_df.to_csv(output_dir / "sae_layer_summary.csv", index=False)
    readme_lines = [
        "# SAE Round",
        "",
        "Patch-level ReLU-L1 sparse autoencoder over frozen DINOv3 feature maps.",
        "",
        f"Rows after limit: {len(df)}",
        f"Feature dir: `{feature_dir}`",
        f"Device: `{device}`",
        f"Layers: {', '.join(layer.name for layer in layers)}",
        "",
        "## Outputs",
        "",
        "- `sae_layer_summary.csv`: per-layer SAE training/evaluation summary.",
        "- `<layer>/checkpoints/sae.pt`: SAE checkpoint plus feature standardization stats.",
        "- `<layer>/train_log.csv`: epoch-level reconstruction and sparsity losses.",
        "- `<layer>/latent_metrics.csv`: slum patch enrichment, AUROC/AP, and coverage correlation per latent.",
        "- `<layer>/top_examples/`: full-tile overlays for top activating latent patches.",
        "- `<layer>/sae_probe/`: optional tile-level probe on SAE latents when enabled.",
    ]
    (output_dir / "README.md").write_text("\n".join(readme_lines), encoding="utf-8")
    return output_dir


def main() -> None:
    args = build_parser().parse_args()
    config = load_yaml(args.config)
    config = apply_cli_overrides(config, args)
    output_dir = run_round(config, dry_run=args.dry_run)
    print(f"SAE round outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
