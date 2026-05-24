from __future__ import annotations

import numpy as np
import pandas as pd

from .weak_supervision_utils import finite_or_nan, import_torch, set_seed


def binary_metrics(y_true: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    pred = (prob >= 0.5).astype(np.float32)
    y = y_true.astype(np.float32)
    tp = float(((pred == 1) & (y == 1)).sum())
    tn = float(((pred == 0) & (y == 0)).sum())
    fp = float(((pred == 1) & (y == 0)).sum())
    fn = float(((pred == 0) & (y == 1)).sum())
    acc = (tp + tn) / max(tp + tn + fp + fn, 1.0)
    pos_recall = tp / max(tp + fn, 1.0)
    neg_recall = tn / max(tn + fp, 1.0)
    balanced_acc = 0.5 * (pos_recall + neg_recall)
    precision = tp / max(tp + fp, 1.0)
    recall = pos_recall
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)

    roc_auc = float("nan")
    average_precision = float("nan")
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score

        if len(np.unique(y)) > 1:
            roc_auc = float(roc_auc_score(y, prob))
            average_precision = float(average_precision_score(y, prob))
    except Exception:
        pass

    return {
        "accuracy": finite_or_nan(acc),
        "balanced_accuracy": finite_or_nan(balanced_acc),
        "precision": finite_or_nan(precision),
        "recall": finite_or_nan(recall),
        "f1": finite_or_nan(f1),
        "roc_auc": finite_or_nan(roc_auc),
        "average_precision": finite_or_nan(average_precision),
        "positive_rate": finite_or_nan(float(y.mean()) if len(y) else float("nan")),
        "n": int(len(y)),
    }


def train_logistic_probe(
    x: np.ndarray,
    y: np.ndarray,
    splits: dict[str, np.ndarray],
    selected_features: np.ndarray,
    backend: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    class_weight: str,
    standardize: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    torch = import_torch()
    if backend == "gpu":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested for probe training but is not available.")
        device = "cuda"
    else:
        device = "cpu"

    set_seed(seed)
    train_idx = splits["train"]
    x_sel = x[:, selected_features].astype(np.float32)
    if standardize:
        train_mean = x_sel[train_idx].mean(axis=0, keepdims=True)
        train_std = x_sel[train_idx].std(axis=0, keepdims=True)
        train_std = np.where(train_std < 1e-8, 1.0, train_std)
        x_sel = (x_sel - train_mean) / train_std

    model = torch.nn.Linear(x_sel.shape[1], 1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    if class_weight == "balanced":
        n_pos = float(y[train_idx].sum())
        n_neg = float(len(train_idx) - n_pos)
        pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], dtype=torch.float32, device=device)
    else:
        pos_weight = None
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    x_train = torch.as_tensor(x_sel[train_idx], dtype=torch.float32)
    y_train = torch.as_tensor(y[train_idx, None], dtype=torch.float32)

    history = []
    for epoch in range(epochs):
        perm = torch.randperm(len(train_idx))
        losses = []
        model.train()
        for start in range(0, len(train_idx), batch_size):
            idx = perm[start : start + batch_size]
            xb = x_train[idx].to(device)
            yb = y_train[idx].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses))})

    model.eval()
    metric_rows = []
    prediction_rows = []
    with torch.no_grad():
        for split_name, idx in splits.items():
            if len(idx) == 0:
                continue
            xb = torch.as_tensor(x_sel[idx], dtype=torch.float32, device=device)
            logits = model(xb).squeeze(1)
            prob = torch.sigmoid(logits).detach().cpu().numpy()
            logits_np = logits.detach().cpu().numpy()
            metrics = binary_metrics(y[idx], prob)
            metric_rows.append({"split": split_name, "seed": seed, **metrics})
            pred = (prob >= 0.5).astype(np.float32)
            for local_row, y_true, logit, score, y_pred in zip(idx, y[idx], logits_np, prob, pred):
                prediction_rows.append(
                    {
                        "split": split_name,
                        "seed": int(seed),
                        "local_row": int(local_row),
                        "y_true": float(y_true),
                        "logit": float(logit),
                        "prob": float(score),
                        "pred": float(y_pred),
                    }
                )

    weights = model.weight.detach().cpu().numpy().reshape(-1)
    coef_df = pd.DataFrame(
        {
            "rank": np.arange(1, len(selected_features) + 1),
            "feature": selected_features.astype(int),
            "standardized_weight": weights,
        }
    )
    history_df = pd.DataFrame(history)
    metrics_df = pd.DataFrame(metric_rows)
    predictions_df = pd.DataFrame(prediction_rows)
    metrics_df["final_train_loss"] = float(history_df["loss"].iloc[-1]) if not history_df.empty else float("nan")
    return metrics_df, coef_df, predictions_df
