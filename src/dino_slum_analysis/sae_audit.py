from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


MANUAL_COLUMNS = [
    "visual_slum",
    "localization",
    "visual_pattern",
    "possible_confounder",
    "confidence",
    "keep_for_paper",
    "notes",
]


def parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_int_list(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def threshold_label(threshold: float) -> str:
    text = f"{threshold:g}".replace("-", "m").replace(".", "p")
    return text


def resolve_overlay_path(raw_path: object, top_examples_dir: Path, latent: int) -> str:
    if pd.isna(raw_path):
        return ""
    raw = Path(str(raw_path))
    if raw.exists():
        return str(raw)

    parts = raw.parts
    if "top_examples" in parts:
        idx = parts.index("top_examples")
        candidate = top_examples_dir.joinpath(*parts[idx + 1 :])
        if candidate.exists():
            return str(candidate)

    candidate = top_examples_dir / f"latent{int(latent):04d}" / raw.name
    if candidate.exists():
        return str(candidate)
    return str(raw_path)


def load_top_examples(path: str | Path) -> tuple[pd.DataFrame, Path]:
    csv_path = Path(path).expanduser().resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"top_examples.csv not found: {csv_path}")
    df = pd.read_csv(csv_path)
    required = {"latent", "rank", "activation", "stem", "patch_y", "patch_x", "patch_slum_fraction", "overlay_path"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns in {csv_path}: {missing}")
    top_examples_dir = csv_path.parent
    df = df.sort_values(["latent", "rank"]).reset_index(drop=True)
    df["resolved_overlay_path"] = [
        resolve_overlay_path(path_value, top_examples_dir=top_examples_dir, latent=int(latent))
        for path_value, latent in zip(df["overlay_path"], df["latent"])
    ]
    df["overlay_exists"] = df["resolved_overlay_path"].map(lambda value: Path(str(value)).exists())
    return df, top_examples_dir


def add_mask_hit_columns(df: pd.DataFrame, thresholds: list[float]) -> pd.DataFrame:
    out = df.copy()
    for threshold in thresholds:
        label = threshold_label(threshold)
        out[f"mask_hit_gt_{label}"] = out["patch_slum_fraction"] > threshold
    return out


def summarize_latent_group(group: pd.DataFrame, thresholds: list[float], top_ks: list[int]) -> dict[str, object]:
    group = group.sort_values("rank")
    row: dict[str, object] = {
        "latent": int(group["latent"].iloc[0]),
        "n_examples": int(len(group)),
        "rank_min": int(group["rank"].min()),
        "rank_max": int(group["rank"].max()),
        "activation_mean": float(group["activation"].mean()),
        "activation_max": float(group["activation"].max()),
        "activation_min": float(group["activation"].min()),
        "slum_fraction_mean": float(group["patch_slum_fraction"].mean()),
        "slum_fraction_median": float(group["patch_slum_fraction"].median()),
        "slum_fraction_max": float(group["patch_slum_fraction"].max()),
        "unique_tiles": int(group["stem"].nunique()),
        "overlay_exists_rate": float(group["overlay_exists"].mean()),
    }

    stem_counts = group["stem"].value_counts()
    if len(stem_counts):
        row["dominant_stem"] = str(stem_counts.index[0])
        row["dominant_stem_count"] = int(stem_counts.iloc[0])
        row["dominant_stem_share"] = float(stem_counts.iloc[0] / len(group))
    else:
        row["dominant_stem"] = ""
        row["dominant_stem_count"] = 0
        row["dominant_stem_share"] = float("nan")

    for threshold in thresholds:
        label = threshold_label(threshold)
        hit = group["patch_slum_fraction"] > threshold
        row[f"mask_precision_gt_{label}"] = float(hit.mean())
        row[f"mask_hits_gt_{label}"] = int(hit.sum())
        for top_k in top_ks:
            subset = group.head(top_k)
            if subset.empty:
                continue
            hit_k = subset["patch_slum_fraction"] > threshold
            row[f"precision_at_{min(top_k, len(subset))}_gt_{label}"] = float(hit_k.mean())
            row[f"hits_at_{min(top_k, len(subset))}_gt_{label}"] = int(hit_k.sum())

    for top_k in top_ks:
        subset = group.head(top_k)
        if subset.empty:
            continue
        k = min(top_k, len(subset))
        row[f"mean_slum_fraction_at_{k}"] = float(subset["patch_slum_fraction"].mean())
        row[f"mean_activation_at_{k}"] = float(subset["activation"].mean())
        row[f"unique_tiles_at_{k}"] = int(subset["stem"].nunique())

    return row


def summarize_top_examples(df: pd.DataFrame, thresholds: list[float], top_ks: list[int]) -> pd.DataFrame:
    rows = [summarize_latent_group(group, thresholds, top_ks) for _, group in df.groupby("latent", sort=True)]
    summary = pd.DataFrame(rows)
    primary_threshold = threshold_label(thresholds[0])
    sort_col = f"mask_precision_gt_{primary_threshold}"
    if sort_col in summary.columns:
        summary = summary.sort_values([sort_col, "slum_fraction_mean", "activation_mean"], ascending=[False, False, False])
    return summary.reset_index(drop=True)


def build_manual_template(df: pd.DataFrame, thresholds: list[float]) -> pd.DataFrame:
    keep_cols = [
        "latent",
        "rank",
        "activation",
        "stem",
        "csv_row",
        "split",
        "patch_y",
        "patch_x",
        "patch_slum_fraction",
    ]
    keep_cols = [col for col in keep_cols if col in df.columns]
    mask_cols = [f"mask_hit_gt_{threshold_label(t)}" for t in thresholds]
    out = df[keep_cols + mask_cols + ["resolved_overlay_path"]].copy()
    for col in MANUAL_COLUMNS:
        out[col] = ""
    return out


def markdown_table(df: pd.DataFrame, columns: list[str], max_rows: int = 30) -> str:
    if df.empty:
        return ""
    use = df[columns].head(max_rows).copy()
    for col in use.select_dtypes(include=[np.floating]).columns:
        use[col] = use[col].map(lambda value: "" if pd.isna(value) else f"{value:.3f}")
    return use.to_markdown(index=False)


def write_report(
    path: Path,
    top_examples_csv: Path,
    enriched_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    thresholds: list[float],
    top_ks: list[int],
) -> None:
    primary = threshold_label(thresholds[0])
    lines = [
        "# SAE Top-Examples Audit",
        "",
        f"Source CSV: `{top_examples_csv}`",
        f"Rows: {len(enriched_df)}",
        f"Latents: {enriched_df['latent'].nunique()}",
        f"Thresholds: {', '.join(str(x) for x in thresholds)}",
        f"Top-k cutoffs: {', '.join(str(x) for x in top_ks)}",
        "",
        "## Automatic Mask-Overlap Summary",
        "",
        "A `mask_hit` means the highlighted top-activation DINO patch has `patch_slum_fraction` above the threshold.",
        "The default scientific sanity check is `patch_slum_fraction > 0`, matching the SAE evaluation label.",
        "",
    ]
    main_cols = [
        "latent",
        "n_examples",
        f"mask_precision_gt_{primary}",
        "slum_fraction_mean",
        "unique_tiles",
        "dominant_stem_share",
        "activation_mean",
    ]
    main_cols = [col for col in main_cols if col in summary_df.columns]
    lines.extend([markdown_table(summary_df, main_cols, max_rows=50), ""])

    lines.extend(
        [
            "## Tile Concentration Check",
            "",
            "High `dominant_stem_share` means a latent's top examples are concentrated in one tile.",
            "That can still be useful, but it should be interpreted less strongly than a latent whose top examples recur across many tiles.",
            "",
        ]
    )
    tile_cols = ["latent", "unique_tiles", "dominant_stem", "dominant_stem_count", "dominant_stem_share"]
    tile_cols = [col for col in tile_cols if col in summary_df.columns]
    lines.extend([markdown_table(summary_df.sort_values("dominant_stem_share", ascending=False), tile_cols, max_rows=50), ""])

    lines.extend(
        [
            "## Human Audit Instructions",
            "",
            "Use `manual_audit_template.csv` to score each overlay by visual evidence.",
            "",
            "Recommended labels:",
            "",
            "- `visual_slum`: `yes`, `probably`, `unclear`, `no`.",
            "- `localization`: `inside_mask`, `boundary`, `near_mask`, `outside_mask`, `wrong_region`.",
            "- `visual_pattern`: `dense_irregular_roofs`, `narrow_roads`, `bare_soil_roof_mix`, `formal_dense_buildings`, `vegetation`, `road`, `shadow`, `water`, `artifact`.",
            "- `possible_confounder`: `none`, `formal_dense`, `road_edge`, `vegetation_boundary`, `shadow`, `mask_noise`, `tile_edge`, `unknown`.",
            "- `confidence`: `1`, `2`, `3`.",
            "- `keep_for_paper`: `yes`, `no`.",
            "",
            "A strong latent should have high mask precision, visually coherent top examples, and low confounder risk.",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> Path:
    df, top_examples_dir = load_top_examples(args.top_examples_csv)
    thresholds = parse_float_list(args.mask_thresholds)
    top_ks = parse_int_list(args.top_ks)
    if not thresholds:
        raise ValueError("At least one mask threshold is required.")
    if not top_ks:
        raise ValueError("At least one top-k cutoff is required.")

    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else top_examples_dir / "audit"
    output_dir.mkdir(parents=True, exist_ok=True)

    enriched = add_mask_hit_columns(df, thresholds=thresholds)
    summary = summarize_top_examples(enriched, thresholds=thresholds, top_ks=top_ks)
    manual = build_manual_template(enriched, thresholds=thresholds)

    enriched.to_csv(output_dir / "top_examples_audit_enriched.csv", index=False)
    summary.to_csv(output_dir / "latent_audit_summary.csv", index=False)
    manual.to_csv(output_dir / "manual_audit_template.csv", index=False)
    write_report(
        output_dir / "audit_report.md",
        top_examples_csv=Path(args.top_examples_csv).expanduser().resolve(),
        enriched_df=enriched,
        summary_df=summary,
        thresholds=thresholds,
        top_ks=top_ks,
    )
    return output_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit SAE top-example overlays against patch-level slum-mask overlap.")
    parser.add_argument("--top-examples-csv", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--mask-thresholds", default="0,0.25,0.5,0.9")
    parser.add_argument("--top-ks", default="1,3,5,8")
    return parser


def main() -> None:
    output_dir = run(build_parser().parse_args())
    print(f"SAE audit outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
