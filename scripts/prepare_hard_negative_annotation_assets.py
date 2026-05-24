from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


CLASS_DEFINITIONS = [
    {
        "class_code": 0,
        "classification": "non_urban",
        "中文解释": "非城市/非建成区。主要是水体、绿地、农田、裸地、空地，建筑和道路纹理很少。",
        "hard_negative_role": "easy negative",
        "标注建议": "如果一眼看过去不是城市建成区，就标 non_urban。",
    },
    {
        "class_code": 1,
        "classification": "built_up_other",
        "中文解释": "建成区但不是 slum，也不是最难的 dense formal。包括低密住宅、工业厂房、道路/铁路/港区、商业设施、稀疏或混合建成区。",
        "hard_negative_role": "medium negative",
        "标注建议": "有明显建筑/道路，但不够密集规则，或类型混合时，优先标 built_up_other。",
    },
    {
        "class_code": 2,
        "classification": "dense_formal",
        "中文解释": "密集但规则/正式的建成区。建筑排列较规则，道路较宽或网格清楚，像公寓楼群、正式住宅区、规则工业/商业建筑群。",
        "hard_negative_role": "hard negative",
        "标注建议": "它应该在视觉密度上接近 slum，但更规则、更正式；这是最关键的一类。",
    },
    {
        "class_code": 3,
        "classification": "unclear",
        "中文解释": "无法可靠判断，或图像质量/覆盖有问题。包括全黑、明显黑边、阴影严重、云/水/边界混合、疑似漏标 slum、类别拿不准。",
        "hard_negative_role": "exclude",
        "标注建议": "不确定就标 unclear，后续 hard-negative 实验会默认排除。",
    },
    {
        "class_code": 4,
        "classification": "slum_existing_label",
        "中文解释": "原始数据里 slum_coverage > 0 的正样本，不是需要人工标注的 hard-negative 类别。",
        "hard_negative_role": "positive",
        "标注建议": "不要把已有 slum 正样本改成四类负样本。",
    },
]


def local_tile_path(dataset_dir: Path, source_path: object, folder: str) -> Path:
    stem = Path(str(source_path)).name
    return dataset_dir / folder / stem


def dark_stats(image_path: Path, dark_threshold: int, side_fraction: float) -> dict[str, object]:
    arr = np.asarray(Image.open(image_path).convert("RGB"))
    dark = arr.max(axis=2) <= int(dark_threshold)
    h, w = dark.shape
    side_w = max(1, int(round(w * side_fraction)))
    side_h = max(1, int(round(h * side_fraction)))
    side_scores = {
        "left": float(dark[:, :side_w].mean()),
        "right": float(dark[:, -side_w:].mean()),
        "top": float(dark[:side_h, :].mean()),
        "bottom": float(dark[-side_h:, :].mean()),
    }
    max_side = max(side_scores, key=side_scores.get)
    return {
        "image_width": int(w),
        "image_height": int(h),
        "black_fraction": float(dark.mean()),
        "max_side_black_fraction": float(side_scores[max_side]),
        "blackest_side": max_side,
        "left_black_fraction": side_scores["left"],
        "right_black_fraction": side_scores["right"],
        "top_black_fraction": side_scores["top"],
        "bottom_black_fraction": side_scores["bottom"],
    }


def mask_stats(mask_path: Path) -> dict[str, object]:
    if not mask_path.exists():
        return {"mask_exists": False, "mask_positive_fraction": np.nan}
    arr = np.asarray(Image.open(mask_path).convert("L"))
    return {"mask_exists": True, "mask_positive_fraction": float((arr > 0).mean())}


def symlink_or_copy(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "copy":
        import shutil

        shutil.copy2(src, dst)
    else:
        try:
            os.symlink(src, dst)
        except OSError:
            import shutil

            shutil.copy2(src, dst)


def write_contact_sheets(rows: pd.DataFrame, output_dir: Path, thumb_size: int = 180, cols: int = 5, rows_per_sheet: int = 4) -> None:
    sheet_dir = output_dir / "contact_sheets"
    sheet_dir.mkdir(parents=True, exist_ok=True)
    selected = rows[rows["needs_hard_negative_label"].eq("yes")].reset_index(drop=True)
    if selected.empty:
        return
    label_h = 28
    cell_w = thumb_size
    cell_h = thumb_size + label_h
    per_sheet = cols * rows_per_sheet
    for start in range(0, len(selected), per_sheet):
        chunk = selected.iloc[start : start + per_sheet]
        sheet = Image.new("RGB", (cols * cell_w, rows_per_sheet * cell_h), "white")
        draw = ImageDraw.Draw(sheet)
        for offset, (_, row) in enumerate(chunk.iterrows()):
            img = Image.open(row["original_image_path"]).convert("RGB")
            img.thumbnail((thumb_size, thumb_size))
            col = offset % cols
            line = offset // cols
            x0 = col * cell_w
            y0 = line * cell_h
            label = f"{row['tile_code']}  {row['stem']}"
            draw.text((x0 + 4, y0 + 6), label, fill="black")
            x = x0 + (cell_w - img.width) // 2
            y = y0 + label_h + (thumb_size - img.height) // 2
            sheet.paste(img, (x, y))
        end = start + len(chunk) - 1
        sheet.save(sheet_dir / f"to_label_{start:04d}_{end:04d}.jpg", quality=92)


def build_assets(args: argparse.Namespace) -> Path:
    dataset_dir = Path(args.dataset_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else dataset_dir / "hard_negative_annotation"
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(dataset_dir / "dataset.csv")
    rows: list[dict[str, object]] = []
    for label_id, row in df.reset_index(drop=True).iterrows():
        image_path = local_tile_path(dataset_dir, row["x_location"], "tiled_input")
        mask_path = local_tile_path(dataset_dir, row["y_location"], "tiled_labels")
        stem = image_path.stem
        code = f"{int(label_id):04d}"
        numbered_image = output_dir / "numbered_images" / f"{code}.png"
        numbered_mask = output_dir / "numbered_masks" / f"{code}_mask.png"
        symlink_or_copy(image_path, numbered_image, mode=args.link_mode)
        symlink_or_copy(mask_path, numbered_mask, mode=args.link_mode)

        dstat = dark_stats(image_path, dark_threshold=args.dark_threshold, side_fraction=args.side_fraction)
        mstat = mask_stats(mask_path)
        all_black = dstat["black_fraction"] >= args.all_black_fraction
        side_black = dstat["max_side_black_fraction"] >= args.side_black_fraction
        is_slum = float(row["slum_coverage"]) > 0.0

        auto_flags = []
        if all_black:
            auto_flags.append("all_black")
        elif side_black:
            auto_flags.append(f"side_black_{dstat['blackest_side']}")

        if is_slum:
            classification = "slum_existing_label"
            keep = "positive"
            needs_label = "no"
        elif auto_flags:
            classification = "unclear"
            keep = "no"
            needs_label = "no"
        else:
            classification = ""
            keep = ""
            needs_label = "yes"

        rows.append(
            {
                "label_id": int(label_id),
                "tile_code": code,
                "stem": stem,
                "dataset_part": row["dataset_part"],
                "slum_coverage": float(row["slum_coverage"]),
                "existing_binary_label": "slum" if is_slum else "non_slum",
                "needs_hard_negative_label": needs_label,
                "classification": classification,
                "keep_for_hard_negative": keep,
                "auto_flag": ";".join(auto_flags) if auto_flags else "",
                **dstat,
                **mstat,
                "numbered_image_path": str(numbered_image),
                "numbered_mask_path": str(numbered_mask),
                "original_image_path": str(image_path),
                "original_mask_path": str(mask_path),
                "notes": "auto: black/black-side image" if auto_flags and not is_slum else "",
            }
        )

    out = pd.DataFrame(rows)
    to_label = out[out["existing_binary_label"].eq("non_slum")].copy()
    definitions = pd.DataFrame(CLASS_DEFINITIONS)
    write_contact_sheets(to_label, output_dir=output_dir)

    out.to_csv(output_dir / "tile_id_mapping.csv", index=False)
    to_label.to_csv(output_dir / "hard_negative_label_sheet.csv", index=False)
    definitions.to_csv(output_dir / "class_definitions.csv", index=False)

    summary = pd.DataFrame(
        [
            {"item": "total_tiles", "value": len(out)},
            {"item": "slum_existing_label_tiles", "value": int(out["existing_binary_label"].eq("slum").sum())},
            {"item": "non_slum_tiles", "value": int(out["existing_binary_label"].eq("non_slum").sum())},
            {"item": "needs_manual_label_non_slum", "value": int(to_label["needs_hard_negative_label"].eq("yes").sum())},
            {"item": "auto_unclear_non_slum", "value": int(to_label["classification"].eq("unclear").sum())},
            {"item": "all_black_tiles", "value": int(out["auto_flag"].eq("all_black").sum())},
            {"item": "side_black_non_all_black_tiles", "value": int(out["auto_flag"].str.startswith("side_black").sum())},
            {"item": "link_mode", "value": args.link_mode},
        ]
    )
    summary.to_csv(output_dir / "annotation_summary.csv", index=False)
    (output_dir / "annotation_workbook_data.json").write_text(
        json.dumps(
            {
                "summary": summary.to_dict(orient="records"),
                "class_definitions": definitions.to_dict(orient="records"),
                "to_label": to_label.to_dict(orient="records"),
                "all_tiles": out.to_dict(orient="records"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return output_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare numbered assets and CSV sheets for hard-negative annotation.")
    parser.add_argument("--dataset-dir", default="Mumbai_MD_2001")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--dark-threshold", type=int, default=8)
    parser.add_argument("--all-black-fraction", type=float, default=0.995)
    parser.add_argument("--side-black-fraction", type=float, default=0.98)
    parser.add_argument("--side-fraction", type=float, default=0.25, help="Fraction of image width/height used as the side strip.")
    parser.add_argument("--link-mode", choices=["symlink", "copy"], default="symlink")
    return parser


def main() -> None:
    output_dir = build_assets(build_parser().parse_args())
    print(f"Hard-negative annotation assets saved to: {output_dir}")


if __name__ == "__main__":
    main()
