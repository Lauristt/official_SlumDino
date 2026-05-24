from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import TileDataset, collate_tiles
from .modeling import extract_feature_maps, load_dino_feature_extractor, load_model_config, resolve_device
from .paths import default_dataset_paths, resolve_project_root
from .visualization import (
    aggregate_feature_map,
    extract_boundary,
    load_mask,
    resize_map_to_image,
    save_heatmap_png,
    save_overlay_png,
    save_rgb_png,
)


def parse_methods(methods: str) -> list[str]:
    return [item.strip() for item in methods.split(",") if item.strip()]


def parse_layers(layer_indices: str | None) -> list[int] | None:
    if not layer_indices:
        return None
    return [int(item.strip()) for item in layer_indices.split(",") if item.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract DINOv3 feature maps and diagnostic visualizations.")
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--dataset-name", default="Mumbai_MD_2001")
    parser.add_argument("--csv-path", default=None)
    parser.add_argument("--norm-file", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--dino-repo-path", default=None)
    parser.add_argument("--model-config-json", default=None)
    parser.add_argument("--weights-path", default=None)
    parser.add_argument("--device", default="cuda", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--methods", default="pca3_rgb")
    parser.add_argument("--limit", default="all")
    parser.add_argument("--selection", default="all", choices=["all", "head", "random", "mixed", "slum_first"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--layer-indices", default=None, help="Comma-separated zero-based DINO block indices.")
    parser.add_argument("--n-last", type=int, default=1)
    parser.add_argument("--alpha", type=float, default=0.40)
    parser.add_argument("--cmap", default="jet")
    parser.add_argument("--amp", action="store_true", help="Use CUDA autocast with bfloat16.")
    parser.add_argument("--compile", action="store_true", help="Compile model on PyTorch 2.x.")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--save-features", dest="save_features", action="store_true")
    parser.add_argument("--no-save-features", dest="save_features", action="store_false")
    parser.set_defaults(save_features=True)
    return parser


def run(args: argparse.Namespace) -> Path:
    project_root = resolve_project_root(args.project_root)
    csv_path, norm_file = default_dataset_paths(project_root, args.dataset_name)
    csv_path = Path(args.csv_path) if args.csv_path else csv_path
    norm_file = Path(args.norm_file) if args.norm_file else norm_file
    output_dir = Path(args.output_dir) if args.output_dir else project_root / "Code_RAs" / "Yuting" / "Output"
    dino_repo_path = Path(args.dino_repo_path) if args.dino_repo_path else project_root / "dinov3"
    model_config_json = Path(args.model_config_json) if args.model_config_json else project_root / "Configs" / "dinov3_sat_large.json"
    weights_path = Path(args.weights_path) if args.weights_path else project_root / "Configs" / "dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth"

    device = resolve_device(args.device)
    model_config = load_model_config(model_config_json)
    model = load_dino_feature_extractor(dino_repo_path, model_config, device=device, weights_path=weights_path)
    if args.compile:
        model = torch.compile(model)

    dataset = TileDataset(
        csv_path=csv_path,
        norm_file=norm_file,
        project_root=project_root,
        limit=args.limit,
        selection=args.selection,
        seed=args.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
        collate_fn=collate_tiles,
    )

    feat_dir = output_dir / "features"
    heat_dir = output_dir / "heatmaps"
    overlay_dir = output_dir / "overlays"
    rgb_dir = output_dir / "rgb_pca"
    for directory in (feat_dir, heat_dir, overlay_dir, rgb_dir):
        directory.mkdir(parents=True, exist_ok=True)

    methods = parse_methods(args.methods)
    layer_indices = parse_layers(args.layer_indices)
    feature_dim = int(model_config["feature_dim"])

    records = []
    amp_context = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if args.amp and device == "cuda"
        else nullcontext()
    )

    for batch in tqdm(loader, desc="Processing tiles"):
        image_paths = batch["image_paths"]
        mask_paths = batch["mask_paths"]
        image_uint8 = batch["image_uint8"]
        image_norm = batch["image_norm"].to(device, non_blocking=True)

        with torch.no_grad(), amp_context:
            named_features = extract_feature_maps(
                model,
                image_norm,
                feature_dim=feature_dim,
                layer_indices=layer_indices,
                n_last=args.n_last,
            )

        for i, image_path in enumerate(image_paths):
            stem = Path(image_path).stem
            img_hwc = image_uint8[i].detach().cpu().permute(1, 2, 0).numpy().astype("uint8")
            out_hw = (img_hwc.shape[0], img_hwc.shape[1])
            mask = load_mask(mask_paths[i], out_hw=out_hw)
            boundary = extract_boundary(mask) if mask is not None else None

            for layer_name, feature_batch in named_features:
                feat_chw = feature_batch[i].detach().cpu()
                suffix = "" if layer_name == "final" else f"_{layer_name}"
                feat_path = feat_dir / f"{stem}{suffix}.pt"
                if args.save_features and not (args.skip_existing and feat_path.exists()):
                    torch.save(feat_chw, feat_path)

                for method in methods:
                    arr = aggregate_feature_map(feat_chw, method=method)
                    resized = resize_map_to_image(arr, out_hw=out_hw)
                    name = f"{stem}{suffix}_{method}"
                    if method == "pca3_rgb":
                        save_rgb_png(resized, rgb_dir / f"{name}.png")
                        save_overlay_png(img_hwc, resized, overlay_dir / f"{name}_overlay.png", boundary=boundary, alpha=args.alpha)
                    else:
                        save_heatmap_png(resized, heat_dir / f"{name}.png", cmap=args.cmap)
                        save_overlay_png(
                            img_hwc,
                            resized,
                            overlay_dir / f"{name}_overlay.png",
                            boundary=boundary,
                            cmap=args.cmap,
                            alpha=args.alpha,
                        )

                records.append(
                    {
                        "image_path": image_path,
                        "mask_path": mask_paths[i],
                        "feature_path": str(feat_path) if args.save_features else "",
                        "layer": layer_name,
                        "status": "ok",
                    }
                )

    pd.DataFrame(records).to_csv(output_dir / "summary.csv", index=False)
    return output_dir


def main() -> None:
    parser = build_parser()
    output_dir = run(parser.parse_args())
    print(f"Done. Outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()

