from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


ALLOWED_NEGATIVE_TYPES = {"non_urban", "built_up_other", "dense_formal", "unclear"}
CONTRASTS = {
    "slum_vs_non_urban": ["non_urban"],
    "slum_vs_all_built_up": ["built_up_other", "dense_formal"],
    "slum_vs_dense_formal": ["dense_formal"],
    "slum_vs_built_up_other": ["built_up_other"],
}


def normalize_series(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip().str.lower().fillna("")


def load_and_merge(workbook_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_tiles = pd.read_excel(workbook_path, sheet_name="All_Tiles_Mapping")
    labels = pd.read_excel(workbook_path, sheet_name="To_Label_NonSlum")

    labels = labels.copy()
    labels["classification_edit"] = normalize_series(labels["classification"])
    labels["keep_edit"] = normalize_series(labels["keep_for_hard_negative"])

    merged = all_tiles.drop(columns=["classification", "keep_for_hard_negative"], errors="ignore").merge(
        labels[["label_id", "classification_edit", "keep_edit"]],
        on="label_id",
        how="left",
    )
    merged["is_slum"] = merged["slum_coverage"].fillna(0.0).astype(float) > 0.0
    merged["hard_negative_type"] = ""
    merged.loc[merged["is_slum"], "hard_negative_type"] = "slum"
    merged.loc[~merged["is_slum"], "hard_negative_type"] = (
        merged.loc[~merged["is_slum"], "classification_edit"].fillna("").replace("", "unlabeled")
    )
    merged["keep_for_hard_negative_final"] = "no"
    keep_types = {"slum", "non_urban", "built_up_other", "dense_formal"}
    merged.loc[merged["hard_negative_type"].isin(keep_types), "keep_for_hard_negative_final"] = "yes"
    return merged, labels


def validate_labels(labels: pd.DataFrame) -> pd.DataFrame:
    manual = labels[normalize_series(labels["needs_hard_negative_label"]).eq("yes")].copy()
    rows = []
    for _, row in manual.iterrows():
        label = str(row["classification_edit"])
        if label == "":
            rows.append({"label_id": row["label_id"], "stem": row["stem"], "issue": "blank_classification", "value": ""})
        elif label not in ALLOWED_NEGATIVE_TYPES:
            rows.append({"label_id": row["label_id"], "stem": row["stem"], "issue": "invalid_classification", "value": label})
    return pd.DataFrame(rows, columns=["label_id", "stem", "issue", "value"])


def split_summary(manifest: pd.DataFrame) -> pd.DataFrame:
    counts = pd.crosstab(manifest["dataset_part"], manifest["hard_negative_type"], margins=True)
    return counts.reset_index()


def contrast_counts(manifest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for contrast, negatives in CONTRASTS.items():
        for split in ["Train", "Validation", "Mask", "All"]:
            data = manifest if split == "All" else manifest[manifest["dataset_part"].eq(split)]
            rows.append(
                {
                    "contrast": contrast,
                    "split": split,
                    "n_pos_slum": int(data["hard_negative_type"].eq("slum").sum()),
                    "n_neg": int(data["hard_negative_type"].isin(negatives).sum()),
                    "neg_types": "+".join(negatives),
                }
            )
    return pd.DataFrame(rows)


def contrast_membership(manifest: pd.DataFrame, splits: set[str]) -> pd.DataFrame:
    pieces = []
    for contrast, negatives in CONTRASTS.items():
        data = manifest[
            manifest["dataset_part"].isin(splits)
            & (manifest["hard_negative_type"].eq("slum") | manifest["hard_negative_type"].isin(negatives))
        ].copy()
        data["contrast"] = contrast
        data["contrast_label"] = data["hard_negative_type"].eq("slum").astype(int)
        data["contrast_label_name"] = data["contrast_label"].map({1: "slum_pos", 0: "hard_negative"})
        pieces.append(
            data[
                [
                    "contrast",
                    "label_id",
                    "tile_code",
                    "stem",
                    "dataset_part",
                    "slum_coverage",
                    "hard_negative_type",
                    "contrast_label",
                    "contrast_label_name",
                    "original_image_path",
                    "original_mask_path",
                ]
            ]
        )
    return pd.concat(pieces, ignore_index=True)


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    data = df.fillna("").astype(str)
    headers = list(data.columns)
    rows = data.values.tolist()
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell).replace("|", "\\|") for cell in row) + " |")
    return "\n".join(lines)


def write_report(output_dir: Path, manifest: pd.DataFrame, counts: pd.DataFrame, contrasts: pd.DataFrame, issues: pd.DataFrame) -> None:
    strict = contrasts[contrasts["split"].isin(["Train", "Validation"])].copy()
    lines = [
        "# Hard-Negative Annotation Analysis",
        "",
        "## Label Validation",
        "",
        f"- Manual label issues: {len(issues)}",
        f"- Total tiles: {len(manifest)}",
        f"- Slum positives from existing masks: {int(manifest['hard_negative_type'].eq('slum').sum())}",
        f"- Non-urban negatives: {int(manifest['hard_negative_type'].eq('non_urban').sum())}",
        f"- Built-up-other negatives: {int(manifest['hard_negative_type'].eq('built_up_other').sum())}",
        f"- Dense-formal negatives: {int(manifest['hard_negative_type'].eq('dense_formal').sum())}",
        f"- Unclear/excluded tiles: {int(manifest['hard_negative_type'].eq('unclear').sum())}",
        "",
        "## Split Summary",
        "",
        markdown_table(counts),
        "",
        "## Contrast Counts",
        "",
        markdown_table(contrasts),
        "",
        "## Main Recommendation",
        "",
        "- Treat `slum_vs_all_built_up` as the main medium-hard contrast.",
        "- Treat `slum_vs_dense_formal` as the scientific core hard-negative contrast.",
        "- Treat `slum_vs_non_urban` as an easy sanity check; Train/Validation has few non-urban negatives, so do not overclaim from it.",
        "",
        "## Strict Train/Validation Counts",
        "",
        markdown_table(strict),
    ]
    if len(issues):
        lines.extend(["", "## Issues", "", markdown_table(issues)])
    (output_dir / "hard_negative_annotation_analysis.md").write_text("\n".join(lines), encoding="utf-8")


def write_contrast_datasets(output_dir: Path, manifest: pd.DataFrame, dataset_csv: Path) -> None:
    if not dataset_csv.exists():
        return
    source = pd.read_csv(dataset_csv)
    contrast_root = output_dir / "contrast_datasets"
    contrast_root.mkdir(parents=True, exist_ok=True)
    commands = [
        "# Hard-Negative Weak-Supervision Commands",
        "",
        "Run from the project root on the server after pulling the code and placing the contrast CSVs under the same relative path.",
        "",
    ]
    for contrast, negatives in CONTRASTS.items():
        selected = manifest[
            manifest["dataset_part"].isin(["Train", "Validation"])
            & (manifest["hard_negative_type"].eq("slum") | manifest["hard_negative_type"].isin(negatives))
        ].copy()
        rows = source.iloc[selected["label_id"].astype(int).to_numpy()].copy()
        rows["contrast"] = contrast
        rows["hard_negative_type"] = selected["hard_negative_type"].to_numpy()
        rows["contrast_label"] = selected["hard_negative_type"].eq("slum").astype(int).to_numpy()
        rows["contrast_label_name"] = rows["contrast_label"].map({1: "slum_pos", 0: "hard_negative"})

        contrast_dir = contrast_root / contrast
        contrast_dir.mkdir(parents=True, exist_ok=True)
        csv_path = contrast_dir / "dataset.csv"
        rows.to_csv(csv_path, index=False)
        rows["dataset_part"].value_counts().rename_axis("dataset_part").reset_index(name="n").to_csv(
            contrast_dir / "split_counts.csv", index=False
        )
        pd.crosstab(rows["dataset_part"], rows["hard_negative_type"], margins=True).to_csv(
            contrast_dir / "type_counts.csv"
        )

        commands.extend(
            [
                f"## {contrast}",
                "",
                "```bash",
                "PYTHONPATH=\"$PWD:$PWD/src\" .venv_probe/bin/python -m Rounds.run_weak_supervision \\",
                "  --config Rounds/configs/weak_supervision_mumbai.yaml \\",
                "  --feature-dir Code_RAs/Yuting/Output \\",
                f"  --output-dir Rounds/outputs/hard_negatives/{contrast} \\",
                f"  --set dataset.csv_path=Dataset/Mumbai_MD_2001/hard_negative_annotation/analysis/contrast_datasets/{contrast}/dataset.csv \\",
                "  --filter-backend cpu \\",
                "  --probe-backend cpu",
                "```",
                "",
            ]
        )
    (output_dir / "run_hard_negative_commands.md").write_text("\n".join(commands), encoding="utf-8")


def run(args: argparse.Namespace) -> Path:
    workbook = Path(args.workbook).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else workbook.parent / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest, labels = load_and_merge(workbook)
    issues = validate_labels(labels)
    counts = split_summary(manifest)
    contrasts = contrast_counts(manifest)
    membership_train_val = contrast_membership(manifest, splits={"Train", "Validation"})

    manifest.to_csv(output_dir / "hard_negative_manifest.csv", index=False)
    counts.to_csv(output_dir / "hard_negative_split_summary.csv", index=False)
    contrasts.to_csv(output_dir / "hard_negative_contrast_counts.csv", index=False)
    membership_train_val.to_csv(output_dir / "hard_negative_contrast_membership_train_val.csv", index=False)
    issues.to_csv(output_dir / "hard_negative_label_issues.csv", index=False)
    write_report(output_dir, manifest=manifest, counts=counts, contrasts=contrasts, issues=issues)
    dataset_csv = Path(args.dataset_csv).expanduser().resolve() if args.dataset_csv else workbook.parents[1] / "dataset.csv"
    write_contrast_datasets(output_dir, manifest=manifest, dataset_csv=dataset_csv)
    return output_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze hard-negative annotation workbook and export experiment manifests.")
    parser.add_argument("--workbook", default="Mumbai_MD_2001/hard_negative_annotation/hard_negative_annotation.xlsx")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--dataset-csv", default=None, help="Original Mumbai dataset.csv used to export contrast-specific dataset CSVs.")
    return parser


def main() -> None:
    output_dir = run(build_parser().parse_args())
    print(f"Hard-negative annotation analysis saved to: {output_dir}")


if __name__ == "__main__":
    main()
