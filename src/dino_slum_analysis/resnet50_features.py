from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.io import read_image
from torchvision.models import ResNet50_Weights, resnet50
from torchvision.transforms import Normalize
from tqdm import tqdm

from .paths import default_dataset_paths, load_dataset_frame, resolve_project_root


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ResNetTileDataset(Dataset):
    """Tile dataset with ImageNet normalization for torchvision ResNet baselines."""

    def __init__(
        self,
        csv_path: str | Path,
        project_root: str | Path,
        limit: str | int | None = None,
        selection: str = "all",
        seed: int = 42,
    ) -> None:
        self.df = load_dataset_frame(
            csv_path=csv_path,
            project_root=project_root,
            limit=limit,
            selection=selection,
            seed=seed,
        )
        if "x_location" not in self.df.columns:
            raise ValueError("CSV must contain column 'x_location'.")
        self.normalize = Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, object]:
        row = self.df.iloc[idx]
        image_path = str(row["x_location"])
        image_uint8 = read_image(image_path)
        if image_uint8.shape[0] == 4:
            image_uint8 = image_uint8[:3]
        elif image_uint8.shape[0] == 1:
            image_uint8 = image_uint8.repeat(3, 1, 1)

        image_float = image_uint8.float() / 255.0
        return {
            "image_path": image_path,
            "image_norm": self.normalize(image_float),
        }


def collate_resnet_tiles(batch: list[dict[str, object]]) -> dict[str, object]:
    return {
        "image_paths": [str(x["image_path"]) for x in batch],
        "image_norm": torch.stack([x["image_norm"] for x in batch], dim=0),
    }


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return device


def resolve_csv_path(project_root: Path, dataset_name: str, csv_path: str | None) -> Path:
    if csv_path:
        return Path(csv_path).expanduser().resolve()
    default_csv, _ = default_dataset_paths(project_root, dataset_name)
    if default_csv.exists():
        return default_csv
    fallback = project_root / dataset_name / "dataset.csv"
    if fallback.exists():
        return fallback
    return default_csv


def load_resnet50_feature_extractor(weights_name: str, device: str) -> nn.Module:
    if weights_name == "none":
        weights = None
    elif weights_name == "imagenet1k_v1":
        weights = ResNet50_Weights.IMAGENET1K_V1
    elif weights_name == "imagenet1k_v2":
        weights = ResNet50_Weights.IMAGENET1K_V2
    else:
        raise ValueError("weights must be one of: imagenet1k_v2, imagenet1k_v1, none")

    model = resnet50(weights=weights)
    # Keep the final convolutional map before global average pooling and fc.
    feature_extractor = nn.Sequential(*list(model.children())[:-2])
    feature_extractor.eval()
    feature_extractor.to(device)
    return feature_extractor


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract ImageNet-pretrained ResNet50 feature maps for baseline weak-supervision probes."
    )
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--dataset-name", default="Mumbai_MD_2001")
    parser.add_argument("--csv-path", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--weights", default="imagenet1k_v2", choices=["imagenet1k_v2", "imagenet1k_v1", "none"])
    parser.add_argument("--device", default="cuda", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--limit", default="all")
    parser.add_argument("--selection", default="all", choices=["all", "head", "random", "mixed", "slum_first"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true", help="Use CUDA autocast with float16.")
    parser.add_argument("--compile", action="store_true", help="Compile the feature extractor on PyTorch 2.x.")
    parser.add_argument("--skip-existing", action="store_true")
    return parser


def run(args: argparse.Namespace) -> Path:
    project_root = resolve_project_root(args.project_root)
    csv_path = resolve_csv_path(project_root, args.dataset_name, args.csv_path)
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else project_root / "Code_RAs" / "Yuting" / "Output_resnet50_imagenet"
    )
    feature_dir = output_dir / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    model = load_resnet50_feature_extractor(args.weights, device=device)
    if args.compile:
        model = torch.compile(model)

    dataset = ResNetTileDataset(
        csv_path=csv_path,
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
        collate_fn=collate_resnet_tiles,
    )

    amp_context = (
        torch.autocast(device_type="cuda", dtype=torch.float16)
        if args.amp and device == "cuda"
        else nullcontext()
    )

    records = []
    for batch in tqdm(loader, desc="Extracting ResNet50 features"):
        image_paths = batch["image_paths"]
        missing = []
        for i, image_path in enumerate(image_paths):
            stem = Path(image_path).stem
            feature_path = feature_dir / f"{stem}.pt"
            if args.skip_existing and feature_path.exists():
                records.append(
                    {
                        "image_path": image_path,
                        "feature_path": str(feature_path),
                        "model": "resnet50",
                        "weights": args.weights,
                        "status": "skipped_existing",
                    }
                )
            else:
                missing.append(i)

        if not missing:
            continue

        images = batch["image_norm"][missing].to(device, non_blocking=True)
        with torch.no_grad(), amp_context:
            features = model(images).detach().cpu().float()

        for out_i, batch_i in enumerate(missing):
            image_path = image_paths[batch_i]
            stem = Path(image_path).stem
            feature_path = feature_dir / f"{stem}.pt"
            torch.save(features[out_i], feature_path)
            records.append(
                {
                    "image_path": image_path,
                    "feature_path": str(feature_path),
                    "model": "resnet50",
                    "weights": args.weights,
                    "status": "ok",
                    "feature_shape": "x".join(str(v) for v in features[out_i].shape),
                }
            )

    summary = pd.DataFrame(records)
    summary.to_csv(output_dir / "summary.csv", index=False)
    metadata = {
        "model": "torchvision.models.resnet50",
        "weights": args.weights,
        "feature_layer": "layer4 output before avgpool/fc",
        "feature_shape_for_512": "2048x16x16",
        "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
        "csv_path": str(csv_path),
        "n_records": int(len(summary)),
    }
    pd.Series(metadata, dtype="object").to_json(output_dir / "metadata.json", indent=2)
    return output_dir


def main() -> None:
    output_dir = run(build_parser().parse_args())
    print(f"ResNet50 feature outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
