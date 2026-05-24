from __future__ import annotations

import heapq
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import Rectangle
from tqdm import tqdm

from .sae import ReLUSparseAutoencoder
from .sae_data import (
    PatchFeatureRecord,
    load_feature_chw,
    patch_labels_for_record,
    token_batches_for_feature,
)
from .visualization import extract_boundary, load_mask, normalize_map, read_image_hwc, resize_map_to_image


def _init_metric_state(latent_dim: int, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "sum_pos": torch.zeros(latent_dim, dtype=torch.float64, device=device),
        "sum_neg": torch.zeros(latent_dim, dtype=torch.float64, device=device),
        "active_pos": torch.zeros(latent_dim, dtype=torch.float64, device=device),
        "active_neg": torch.zeros(latent_dim, dtype=torch.float64, device=device),
        "sum_z": torch.zeros(latent_dim, dtype=torch.float64, device=device),
        "sum_z2": torch.zeros(latent_dim, dtype=torch.float64, device=device),
        "sum_zy": torch.zeros(latent_dim, dtype=torch.float64, device=device),
        "max_z": torch.zeros(latent_dim, dtype=torch.float32, device=device),
    }


def _update_metric_state(
    state: dict[str, torch.Tensor],
    z: torch.Tensor,
    binary: torch.Tensor,
    coverage: torch.Tensor,
    activation_threshold: float,
) -> tuple[int, int]:
    z64 = z.to(dtype=torch.float64)
    pos = binary > 0.5
    neg = ~pos
    n_pos = int(pos.sum().item())
    n_neg = int(neg.sum().item())
    if n_pos:
        state["sum_pos"] += z64[pos].sum(dim=0)
        state["active_pos"] += (z[pos] > activation_threshold).to(torch.float64).sum(dim=0)
    if n_neg:
        state["sum_neg"] += z64[neg].sum(dim=0)
        state["active_neg"] += (z[neg] > activation_threshold).to(torch.float64).sum(dim=0)
    state["sum_z"] += z64.sum(dim=0)
    state["sum_z2"] += (z64 * z64).sum(dim=0)
    state["sum_zy"] += (z64 * coverage.to(dtype=torch.float64)[:, None]).sum(dim=0)
    state["max_z"] = torch.maximum(state["max_z"], z.max(dim=0).values)
    return n_pos, n_neg


def _histogram_pass(
    model: ReLUSparseAutoencoder,
    records: list[PatchFeatureRecord],
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
    batch_size: int,
    slum_patch_threshold: float,
    max_z: torch.Tensor,
    bins: int,
    latent_chunk_size: int,
    max_eval_tokens: int | None,
    desc: str,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    latent_dim = model.latent_dim
    pos_hist = torch.zeros((latent_dim, bins), dtype=torch.float64, device=device)
    neg_hist = torch.zeros((latent_dim, bins), dtype=torch.float64, device=device)
    safe_max = torch.where(max_z > 0, max_z, torch.ones_like(max_z)).to(device)
    total_seen = 0
    n_pos_total = 0
    n_neg_total = 0

    model.eval()
    with torch.no_grad():
        for record in tqdm(records, desc=desc):
            feature = load_feature_chw(record.feature_path)
            feature_hw = (int(feature.shape[1]), int(feature.shape[2]))
            labels = patch_labels_for_record(record, feature_hw=feature_hw, slum_patch_threshold=slum_patch_threshold)
            if labels is None:
                continue
            binary_np, _ = labels
            cursor = 0
            for batch in token_batches_for_feature(feature, mean, std, batch_size=batch_size):
                if max_eval_tokens is not None and total_seen >= max_eval_tokens:
                    break
                if max_eval_tokens is not None:
                    remaining = max_eval_tokens - total_seen
                    batch = batch[:remaining]
                n_batch = int(len(batch))
                if n_batch == 0:
                    break
                binary = torch.as_tensor(binary_np[cursor : cursor + n_batch], dtype=torch.bool, device=device)
                cursor += n_batch
                z = model.encode(batch.to(device, non_blocking=True))
                total_seen += n_batch
                n_pos_total += int(binary.sum().item())
                n_neg_total += int((~binary).sum().item())

                for start in range(0, latent_dim, latent_chunk_size):
                    end = min(start + latent_chunk_size, latent_dim)
                    z_chunk = z[:, start:end]
                    scaled = z_chunk / safe_max[start:end].view(1, -1)
                    bin_idx = torch.clamp((scaled * (bins - 1)).floor().long(), min=0, max=bins - 1)
                    offsets = torch.arange(end - start, device=device).view(1, -1) * bins
                    if binary.any():
                        flat = (bin_idx[binary] + offsets).reshape(-1)
                        counts = torch.bincount(flat, minlength=(end - start) * bins).reshape(end - start, bins)
                        pos_hist[start:end] += counts
                    neg = ~binary
                    if neg.any():
                        flat = (bin_idx[neg] + offsets).reshape(-1)
                        counts = torch.bincount(flat, minlength=(end - start) * bins).reshape(end - start, bins)
                        neg_hist[start:end] += counts
                if max_eval_tokens is not None and total_seen >= max_eval_tokens:
                    break
            if max_eval_tokens is not None and total_seen >= max_eval_tokens:
                break

    return pos_hist.cpu().numpy(), neg_hist.cpu().numpy(), n_pos_total, n_neg_total


def auc_ap_from_histograms(pos_hist: np.ndarray, neg_hist: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pos_desc = pos_hist[:, ::-1]
    neg_desc = neg_hist[:, ::-1]
    tp = np.cumsum(pos_desc, axis=1)
    fp = np.cumsum(neg_desc, axis=1)
    total_pos = np.maximum(pos_hist.sum(axis=1), 1.0)
    total_neg = np.maximum(neg_hist.sum(axis=1), 1.0)
    tpr = tp / total_pos[:, None]
    fpr = fp / total_neg[:, None]
    tpr = np.concatenate([np.zeros((len(tpr), 1)), tpr], axis=1)
    fpr = np.concatenate([np.zeros((len(fpr), 1)), fpr], axis=1)
    auc = np.trapz(tpr, fpr, axis=1)

    precision = tp / np.maximum(tp + fp, 1.0)
    recall = tp / total_pos[:, None]
    recall_prev = np.concatenate([np.zeros((len(recall), 1)), recall[:, :-1]], axis=1)
    ap = ((recall - recall_prev) * precision).sum(axis=1)
    no_pos = pos_hist.sum(axis=1) == 0
    no_neg = neg_hist.sum(axis=1) == 0
    auc[no_pos | no_neg] = np.nan
    ap[no_pos] = np.nan
    return auc, ap


def evaluate_sae_latents(
    model: ReLUSparseAutoencoder,
    records: list[PatchFeatureRecord],
    mean: torch.Tensor,
    std: torch.Tensor,
    device: str,
    batch_size: int,
    slum_patch_threshold: float,
    activation_threshold: float,
    hist_bins: int,
    latent_chunk_size: int,
    max_eval_tokens: int | None = None,
    desc_prefix: str = "SAE eval",
) -> tuple[pd.DataFrame, dict[str, float]]:
    torch_device = torch.device(device)
    model = model.to(torch_device)
    mean = mean.to(torch_device)
    std = std.to(torch_device)
    state = _init_metric_state(model.latent_dim, torch_device)

    n_pos = 0
    n_neg = 0
    n_total = 0
    sum_y = 0.0
    sum_y2 = 0.0
    n_tiles_with_masks = 0

    model.eval()
    with torch.no_grad():
        for record in tqdm(records, desc=f"{desc_prefix}: metric pass"):
            feature = load_feature_chw(record.feature_path)
            feature_hw = (int(feature.shape[1]), int(feature.shape[2]))
            labels = patch_labels_for_record(record, feature_hw=feature_hw, slum_patch_threshold=slum_patch_threshold)
            if labels is None:
                continue
            n_tiles_with_masks += 1
            binary_np, coverage_np = labels
            cursor = 0
            for batch in token_batches_for_feature(feature, mean.cpu(), std.cpu(), batch_size=batch_size):
                if max_eval_tokens is not None and n_total >= max_eval_tokens:
                    break
                if max_eval_tokens is not None:
                    batch = batch[: max_eval_tokens - n_total]
                n_batch = int(len(batch))
                if n_batch == 0:
                    break
                binary = torch.as_tensor(binary_np[cursor : cursor + n_batch], dtype=torch.float32, device=torch_device)
                coverage = torch.as_tensor(coverage_np[cursor : cursor + n_batch], dtype=torch.float32, device=torch_device)
                cursor += n_batch
                z = model.encode(batch.to(torch_device, non_blocking=True))
                added_pos, added_neg = _update_metric_state(state, z, binary, coverage, activation_threshold)
                n_pos += added_pos
                n_neg += added_neg
                n_total += n_batch
                sum_y += float(coverage.sum().detach().cpu())
                sum_y2 += float((coverage * coverage).sum().detach().cpu())
                if max_eval_tokens is not None and n_total >= max_eval_tokens:
                    break
            if max_eval_tokens is not None and n_total >= max_eval_tokens:
                break

    if n_total == 0:
        raise RuntimeError("No SAE evaluation tokens with masks were loaded.")

    pos_hist, neg_hist, hist_pos, hist_neg = _histogram_pass(
        model=model,
        records=records,
        mean=mean.cpu(),
        std=std.cpu(),
        device=torch_device,
        batch_size=batch_size,
        slum_patch_threshold=slum_patch_threshold,
        max_z=state["max_z"].detach(),
        bins=hist_bins,
        latent_chunk_size=latent_chunk_size,
        max_eval_tokens=max_eval_tokens,
        desc=f"{desc_prefix}: AUROC/AP histogram pass",
    )
    auc, ap = auc_ap_from_histograms(pos_hist, neg_hist)

    sum_pos = state["sum_pos"].detach().cpu().numpy()
    sum_neg = state["sum_neg"].detach().cpu().numpy()
    active_pos = state["active_pos"].detach().cpu().numpy()
    active_neg = state["active_neg"].detach().cpu().numpy()
    sum_z = state["sum_z"].detach().cpu().numpy()
    sum_z2 = state["sum_z2"].detach().cpu().numpy()
    sum_zy = state["sum_zy"].detach().cpu().numpy()
    max_z = state["max_z"].detach().cpu().numpy()

    mean_pos = sum_pos / max(n_pos, 1)
    mean_neg = sum_neg / max(n_neg, 1)
    active_rate_pos = active_pos / max(n_pos, 1)
    active_rate_neg = active_neg / max(n_neg, 1)
    enrichment = (active_rate_pos + 1e-12) / (active_rate_neg + 1e-12)
    prevalence = n_pos / max(n_pos + n_neg, 1)
    corr_denom = np.sqrt(np.maximum(n_total * sum_z2 - sum_z * sum_z, 0.0)) * np.sqrt(
        max(n_total * sum_y2 - sum_y * sum_y, 0.0)
    )
    corr = (n_total * sum_zy - sum_z * sum_y) / (corr_denom + 1e-12)

    metrics = pd.DataFrame(
        {
            "latent": np.arange(model.latent_dim, dtype=int),
            "mean_activation_slum": mean_pos,
            "mean_activation_non_slum": mean_neg,
            "diff_slum_minus_non": mean_pos - mean_neg,
            "activation_rate_slum": active_rate_pos,
            "activation_rate_non_slum": active_rate_neg,
            "enrichment_ratio": enrichment,
            "roc_auc": auc,
            "average_precision": ap,
            "ap_baseline": prevalence,
            "corr_slum_fraction": corr,
            "max_activation": max_z,
            "n_slum_patches": int(n_pos),
            "n_non_slum_patches": int(n_neg),
        }
    )
    summary = {
        "n_eval_tiles_with_masks": int(n_tiles_with_masks),
        "n_eval_patches": int(n_total),
        "n_slum_patches": int(n_pos),
        "n_non_slum_patches": int(n_neg),
        "slum_patch_prevalence": float(prevalence),
        "histogram_slum_patches": int(hist_pos),
        "histogram_non_slum_patches": int(hist_neg),
        "hist_bins": int(hist_bins),
    }
    return metrics, summary


def choose_latents_for_visualization(metrics: pd.DataFrame, top_k: int) -> list[int]:
    chunks = []
    if "roc_auc" in metrics:
        chunks.append(metrics.sort_values("roc_auc", ascending=False).head(top_k))
    if "enrichment_ratio" in metrics:
        chunks.append(metrics.sort_values("enrichment_ratio", ascending=False).head(top_k))
    if "average_precision" in metrics:
        chunks.append(metrics.sort_values("average_precision", ascending=False).head(top_k))
    if not chunks:
        return []
    selected = pd.concat(chunks, ignore_index=True)["latent"].drop_duplicates().astype(int).head(top_k).tolist()
    return selected


def _push_heap(heap: list[tuple[float, int, int, int, float]], item: tuple[float, int, int, int, float], limit: int) -> None:
    if len(heap) < limit:
        heapq.heappush(heap, item)
    elif item[0] > heap[0][0]:
        heapq.heapreplace(heap, item)


def find_top_latent_examples(
    model: ReLUSparseAutoencoder,
    records: list[PatchFeatureRecord],
    latents: Iterable[int],
    mean: torch.Tensor,
    std: torch.Tensor,
    device: str,
    batch_size: int,
    slum_patch_threshold: float,
    examples_per_latent: int,
    desc: str = "Finding top SAE examples",
) -> dict[int, list[tuple[float, int, int, int, float]]]:
    selected = [int(x) for x in latents]
    heaps = {latent: [] for latent in selected}
    if not selected:
        return heaps
    torch_device = torch.device(device)
    latent_index = torch.as_tensor(selected, dtype=torch.long, device=torch_device)
    model = model.to(torch_device).eval()
    mean_cpu = mean.cpu()
    std_cpu = std.cpu()

    with torch.no_grad():
        for rec_idx, record in enumerate(tqdm(records, desc=desc)):
            feature = load_feature_chw(record.feature_path)
            feature_hw = (int(feature.shape[1]), int(feature.shape[2]))
            labels = patch_labels_for_record(record, feature_hw=feature_hw, slum_patch_threshold=slum_patch_threshold)
            coverage_np = None if labels is None else labels[1]
            cursor = 0
            for batch in token_batches_for_feature(feature, mean_cpu, std_cpu, batch_size=batch_size):
                z = model.encode(batch.to(torch_device, non_blocking=True)).index_select(1, latent_index)
                for col, latent in enumerate(selected):
                    values, indices = torch.topk(z[:, col], k=min(examples_per_latent, len(z)))
                    for value, local_idx in zip(values.detach().cpu().numpy(), indices.detach().cpu().numpy()):
                        patch_idx = int(cursor + local_idx)
                        patch_y = int(patch_idx // feature_hw[1])
                        patch_x = int(patch_idx % feature_hw[1])
                        frac = float(coverage_np[patch_idx]) if coverage_np is not None else float("nan")
                        _push_heap(
                            heaps[latent],
                            (float(value), int(rec_idx), patch_y, patch_x, frac),
                            limit=examples_per_latent,
                        )
                cursor += int(len(batch))
    return {latent: sorted(heap, reverse=True) for latent, heap in heaps.items()}


def latent_activation_map(
    model: ReLUSparseAutoencoder,
    record: PatchFeatureRecord,
    latent: int,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: str,
    batch_size: int,
) -> np.ndarray:
    feature = load_feature_chw(record.feature_path)
    _, h, w = feature.shape
    torch_device = torch.device(device)
    values = []
    model = model.to(torch_device).eval()
    with torch.no_grad():
        for batch in token_batches_for_feature(feature, mean.cpu(), std.cpu(), batch_size=batch_size):
            z = model.encode(batch.to(torch_device, non_blocking=True))[:, int(latent)]
            values.append(z.detach().cpu())
    return torch.cat(values, dim=0).reshape(h, w).numpy()


def save_latent_overlay_png(
    image_hwc: np.ndarray,
    heatmap_hw: np.ndarray,
    save_path: str | Path,
    patch_y: int,
    patch_x: int,
    boundary: np.ndarray | None = None,
    cmap: str = "magma",
    alpha: float = 0.45,
) -> None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    resized = resize_map_to_image(normalize_map(heatmap_hw), out_hw=(image_hwc.shape[0], image_hwc.shape[1]))
    patch_h = image_hwc.shape[0] / heatmap_hw.shape[0]
    patch_w = image_hwc.shape[1] / heatmap_hw.shape[1]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(image_hwc)
    ax.imshow(resized, cmap=cmap, alpha=alpha)
    if boundary is not None:
        ax.contour(boundary, levels=[0.5], colors="white", linewidths=1.0)
    rect = Rectangle(
        (patch_x * patch_w, patch_y * patch_h),
        patch_w,
        patch_h,
        linewidth=2.0,
        edgecolor="#00ffff",
        facecolor="none",
    )
    ax.add_patch(rect)
    ax.axis("off")
    fig.tight_layout(pad=0)
    fig.savefig(save_path, dpi=200, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def save_top_latent_overlays(
    model: ReLUSparseAutoencoder,
    records: list[PatchFeatureRecord],
    latents: Iterable[int],
    examples: dict[int, list[tuple[float, int, int, int, float]]],
    mean: torch.Tensor,
    std: torch.Tensor,
    output_dir: Path,
    device: str,
    batch_size: int,
    cmap: str,
    alpha: float,
) -> pd.DataFrame:
    rows = []
    output_dir.mkdir(parents=True, exist_ok=True)
    for latent in latents:
        latent_dir = output_dir / f"latent{int(latent):04d}"
        for rank, (value, rec_idx, patch_y, patch_x, slum_fraction) in enumerate(examples.get(int(latent), []), start=1):
            record = records[rec_idx]
            image = read_image_hwc(record.image_path)
            boundary = extract_boundary(load_mask(record.mask_path, out_hw=(image.shape[0], image.shape[1])))
            heatmap = latent_activation_map(
                model=model,
                record=record,
                latent=int(latent),
                mean=mean,
                std=std,
                device=device,
                batch_size=batch_size,
            )
            save_path = latent_dir / f"rank{rank:02d}_{record.stem}_y{patch_y:02d}_x{patch_x:02d}_overlay.png"
            save_latent_overlay_png(
                image_hwc=image,
                heatmap_hw=heatmap,
                save_path=save_path,
                patch_y=patch_y,
                patch_x=patch_x,
                boundary=boundary,
                cmap=cmap,
                alpha=alpha,
            )
            rows.append(
                {
                    "latent": int(latent),
                    "rank": int(rank),
                    "activation": float(value),
                    "stem": record.stem,
                    "csv_row": int(record.csv_row),
                    "split": record.split,
                    "patch_y": int(patch_y),
                    "patch_x": int(patch_x),
                    "patch_slum_fraction": float(slum_fraction),
                    "overlay_path": str(save_path),
                }
            )
    return pd.DataFrame(rows)
