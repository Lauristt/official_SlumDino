from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional

import torch


def load_model_config(model_config_json: str | Path) -> dict[str, object]:
    with open(model_config_json, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return device


def load_dino_feature_extractor(
    repo_path: str | Path,
    model_config: dict[str, object],
    device: str = "cuda",
    weights_path: Optional[str | Path] = None,
) -> torch.nn.Module:
    repo_path = Path(repo_path).expanduser().resolve()
    if not repo_path.exists():
        raise FileNotFoundError(f"DINOv3 local repo not found: {repo_path}")

    if weights_path is None:
        weights_path = model_config.get("weights_path")
    if weights_path is None:
        raise ValueError("weights_path must be supplied or present in model_config.")

    weights_path = Path(weights_path).expanduser().resolve()
    if not weights_path.exists():
        raise FileNotFoundError(f"DINOv3 weights not found: {weights_path}")

    hub_model_name = str(model_config["hub_model_name"])
    model = torch.hub.load(str(repo_path), hub_model_name, source="local", weights=str(weights_path))
    model.eval()
    for param in model.parameters():
        param.requires_grad = False
    model.to(device)
    return model


@torch.no_grad()
def extract_feature_maps(
    dino_model: torch.nn.Module,
    images: torch.Tensor,
    feature_dim: int,
    layer_indices: Optional[Iterable[int]] = None,
    n_last: int = 1,
) -> list[tuple[str, torch.Tensor]]:
    """Return named feature maps as [B, C, h, w] tensors."""

    if layer_indices is not None:
        layers = [int(x) for x in layer_indices]
        outputs = dino_model.get_intermediate_layers(images, n=layers, reshape=True, norm=True)
        names = [f"layer{idx:02d}" for idx in layers]
    else:
        outputs = dino_model.get_intermediate_layers(images, n=n_last, reshape=True, norm=True)
        if n_last == 1:
            names = ["final"]
        else:
            names = [f"last{i}" for i in range(n_last, 0, -1)]

    named = []
    for name, out in zip(names, outputs):
        if out.ndim != 4:
            raise ValueError(f"Expected feature map [B,C,h,w], got {tuple(out.shape)}")
        if int(out.shape[1]) != int(feature_dim):
            raise ValueError(f"Unexpected feature dim for {name}: got {out.shape[1]}, expected {feature_dim}")
        named.append((name, out))
    return named

