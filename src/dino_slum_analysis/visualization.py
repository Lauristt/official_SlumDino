from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def normalize_map(arr: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    arr = arr.astype(np.float32)
    mn = float(np.nanmin(arr))
    mx = float(np.nanmax(arr))
    return (arr - mn) / (mx - mn + eps)


def aggregate_feature_map(feat_chw: torch.Tensor, method: str = "l2") -> np.ndarray:
    if feat_chw.ndim != 3:
        raise ValueError(f"Expected [C,H,W], got shape {tuple(feat_chw.shape)}")

    feat = feat_chw.detach().float()
    c, h, w = feat.shape

    if method == "mean":
        return normalize_map(feat.mean(dim=0).cpu().numpy())
    if method == "l2":
        return normalize_map(torch.norm(feat, dim=0).cpu().numpy())
    if method == "max":
        return normalize_map(feat.max(dim=0).values.cpu().numpy())

    x = feat.view(c, -1).T.contiguous()
    x = x - x.mean(dim=0, keepdim=True)

    if method == "pca1":
        q = min(4, min(x.shape) - 1)
        _, _, v = torch.pca_lowrank(x, q=q, center=False)
        comp = (x @ v[:, :1]).view(h, w).cpu().numpy()
        return normalize_map(comp)

    if method == "pca3_rgb":
        q = min(6, min(x.shape) - 1)
        _, _, v = torch.pca_lowrank(x, q=q, center=False)
        comp = (x @ v[:, :3]).view(h, w, 3).cpu().numpy().astype(np.float32)
        rgb = np.zeros_like(comp, dtype=np.float32)
        for i in range(3):
            rgb[..., i] = normalize_map(comp[..., i])
        return rgb

    raise ValueError(f"Unknown aggregation method: {method}")


def resize_map_to_image(map_arr: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    if map_arr.ndim == 2:
        t = torch.from_numpy(map_arr)[None, None, ...].float()
        out = F.interpolate(t, size=out_hw, mode="bilinear", align_corners=False)
        return out.squeeze().numpy()
    if map_arr.ndim == 3:
        t = torch.from_numpy(map_arr).permute(2, 0, 1)[None, ...].float()
        out = F.interpolate(t, size=out_hw, mode="bilinear", align_corners=False)
        return out.squeeze(0).permute(1, 2, 0).numpy()
    raise ValueError(f"Unsupported ndim for resize: {map_arr.ndim}")


def read_image_hwc(image_path: str | Path) -> np.ndarray:
    image = Image.open(image_path).convert("RGB")
    return np.asarray(image, dtype=np.uint8)


def load_mask(mask_path: Optional[str | Path], out_hw: tuple[int, int]) -> Optional[np.ndarray]:
    if mask_path is None:
        return None
    path = Path(mask_path)
    if not path.exists():
        return None
    mask = Image.open(path).convert("L")
    mask = mask.resize((out_hw[1], out_hw[0]), resample=Image.Resampling.NEAREST)
    arr = np.asarray(mask)
    return (arr > 0).astype(np.uint8)


def extract_boundary(mask: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if mask is None:
        return None
    mask_t = torch.from_numpy(mask.astype(np.float32))[None, None, ...]
    dil = F.max_pool2d(mask_t, kernel_size=3, stride=1, padding=1)
    ero = -F.max_pool2d(-mask_t, kernel_size=3, stride=1, padding=1)
    boundary = (dil - ero).squeeze().numpy()
    return (boundary > 0).astype(np.uint8)


def save_heatmap_png(heatmap_hw: np.ndarray, save_path: str | Path, cmap: str = "viridis") -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 6))
    plt.imshow(heatmap_hw, cmap=cmap)
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(save_path, dpi=200, bbox_inches="tight", pad_inches=0)
    plt.close()


def save_rgb_png(rgb_hwc: np.ndarray, save_path: str | Path) -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    rgb = np.clip(rgb_hwc, 0, 1)
    Image.fromarray((rgb * 255).astype(np.uint8)).save(save_path)


def save_overlay_png(
    image_hwc: np.ndarray,
    overlay_map: np.ndarray,
    save_path: str | Path,
    boundary: Optional[np.ndarray] = None,
    cmap: str = "jet",
    alpha: float = 0.40,
) -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 6))
    plt.imshow(image_hwc)
    if overlay_map.ndim == 2:
        plt.imshow(overlay_map, cmap=cmap, alpha=alpha)
    elif overlay_map.ndim == 3:
        plt.imshow(np.clip(overlay_map, 0, 1), alpha=alpha)
    if boundary is not None:
        plt.contour(boundary, levels=[0.5], colors="white", linewidths=1.2)
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(save_path, dpi=200, bbox_inches="tight", pad_inches=0)
    plt.close()

