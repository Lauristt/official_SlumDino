from __future__ import annotations

import numpy as np
import pandas as pd

from .weak_supervision_utils import import_torch


def _safe_corr_np(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean()
    denom = np.sqrt((xc * xc).sum(axis=0)) * np.sqrt(float((yc * yc).sum())) + 1e-12
    return (xc * yc[:, None]).sum(axis=0) / denom


def filter_scores_cpu(
    x_train: np.ndarray,
    y_train: np.ndarray,
    y_cont_train: np.ndarray | None = None,
) -> pd.DataFrame:
    y = y_train.astype(bool)
    pos = x_train[y]
    neg = x_train[~y]
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("Filter metrics need at least one positive and one negative training sample.")

    mean_pos = pos.mean(axis=0)
    mean_neg = neg.mean(axis=0)
    var_pos = pos.var(axis=0)
    var_neg = neg.var(axis=0)
    diff = mean_pos - mean_neg
    pooled = np.sqrt(((len(pos) - 1) * var_pos + (len(neg) - 1) * var_neg) / max(len(pos) + len(neg) - 2, 1))
    cohen_d = diff / (pooled + 1e-12)
    fisher = (diff * diff) / (var_pos + var_neg + 1e-12)
    corr_binary = _safe_corr_np(x_train, y_train.astype(np.float64))
    if y_cont_train is None:
        corr_cont = np.full_like(corr_binary, np.nan, dtype=np.float64)
    else:
        corr_cont = _safe_corr_np(x_train, y_cont_train.astype(np.float64))

    return pd.DataFrame(
        {
            "feature": np.arange(x_train.shape[1], dtype=int),
            "mean_pos": mean_pos,
            "mean_neg": mean_neg,
            "diff_pos_minus_neg": diff,
            "cohen_d": cohen_d,
            "abs_cohen_d": np.abs(cohen_d),
            "fisher": fisher,
            "corr_binary": corr_binary,
            "abs_corr_binary": np.abs(corr_binary),
            "corr_continuous": corr_cont,
            "abs_corr_continuous": np.abs(corr_cont),
            "n_pos": int(len(pos)),
            "n_neg": int(len(neg)),
        }
    )


def _safe_corr_torch(x, y, torch):
    xc = x - x.mean(dim=0, keepdim=True)
    yc = y - y.mean()
    denom = torch.sqrt((xc * xc).sum(dim=0)) * torch.sqrt((yc * yc).sum()) + 1e-12
    return (xc * yc[:, None]).sum(dim=0) / denom


def filter_scores_gpu(
    x_train: np.ndarray,
    y_train: np.ndarray,
    y_cont_train: np.ndarray | None = None,
    device: str = "cuda",
) -> pd.DataFrame:
    torch = import_torch()
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested for filter metrics but is not available.")

    x = torch.as_tensor(x_train, dtype=torch.float32, device=device)
    y_float = torch.as_tensor(y_train, dtype=torch.float32, device=device)
    y = y_float > 0.5
    pos = x[y]
    neg = x[~y]
    if int(pos.shape[0]) == 0 or int(neg.shape[0]) == 0:
        raise ValueError("Filter metrics need at least one positive and one negative training sample.")

    mean_pos = pos.mean(dim=0)
    mean_neg = neg.mean(dim=0)
    var_pos = pos.var(dim=0, unbiased=False)
    var_neg = neg.var(dim=0, unbiased=False)
    diff = mean_pos - mean_neg
    pooled = torch.sqrt(((pos.shape[0] - 1) * var_pos + (neg.shape[0] - 1) * var_neg) / max(pos.shape[0] + neg.shape[0] - 2, 1))
    cohen_d = diff / (pooled + 1e-12)
    fisher = (diff * diff) / (var_pos + var_neg + 1e-12)
    corr_binary = _safe_corr_torch(x, y_float, torch)
    if y_cont_train is None:
        corr_cont = torch.full_like(corr_binary, float("nan"))
    else:
        y_cont = torch.as_tensor(y_cont_train, dtype=torch.float32, device=device)
        corr_cont = _safe_corr_torch(x, y_cont, torch)

    def cpu_np(tensor):
        return tensor.detach().cpu().numpy()

    return pd.DataFrame(
        {
            "feature": np.arange(x_train.shape[1], dtype=int),
            "mean_pos": cpu_np(mean_pos),
            "mean_neg": cpu_np(mean_neg),
            "diff_pos_minus_neg": cpu_np(diff),
            "cohen_d": cpu_np(cohen_d),
            "abs_cohen_d": np.abs(cpu_np(cohen_d)),
            "fisher": cpu_np(fisher),
            "corr_binary": cpu_np(corr_binary),
            "abs_corr_binary": np.abs(cpu_np(corr_binary)),
            "corr_continuous": cpu_np(corr_cont),
            "abs_corr_continuous": np.abs(cpu_np(corr_cont)),
            "n_pos": int(pos.shape[0]),
            "n_neg": int(neg.shape[0]),
        }
    )


def compute_filter_scores(
    x_train: np.ndarray,
    y_train: np.ndarray,
    y_cont_train: np.ndarray | None,
    backend: str,
) -> pd.DataFrame:
    if backend == "cpu":
        return filter_scores_cpu(x_train, y_train, y_cont_train)
    if backend == "gpu":
        return filter_scores_gpu(x_train, y_train, y_cont_train)
    raise ValueError(f"Unknown filter backend: {backend}")


def select_top_features(scores: pd.DataFrame, metric: str, top_k: int) -> pd.DataFrame:
    metric_map = {
        "fisher": "fisher",
        "cohen_d": "abs_cohen_d",
        "abs_cohen_d": "abs_cohen_d",
        "corr_binary": "abs_corr_binary",
        "abs_corr_binary": "abs_corr_binary",
        "corr_continuous": "abs_corr_continuous",
        "abs_corr_continuous": "abs_corr_continuous",
    }
    if metric not in metric_map:
        raise ValueError(f"Unknown selection metric: {metric}")
    sort_col = metric_map[metric]
    return scores.sort_values(sort_col, ascending=False).head(top_k).copy()

