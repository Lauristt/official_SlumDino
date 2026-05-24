from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


class ReLUSparseAutoencoder(torch.nn.Module):
    """One-hidden-layer ReLU SAE for DINO patch-token activations."""

    def __init__(self, input_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.latent_dim = int(latent_dim)
        self.encoder = torch.nn.Linear(self.input_dim, self.latent_dim)
        self.decoder = torch.nn.Linear(self.latent_dim, self.input_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        torch.nn.init.kaiming_uniform_(self.encoder.weight, a=5**0.5)
        torch.nn.init.zeros_(self.encoder.bias)
        torch.nn.init.kaiming_uniform_(self.decoder.weight, a=5**0.5)
        torch.nn.init.zeros_(self.decoder.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.encoder(x))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        x_hat = self.decode(z)
        return x_hat, z


def sae_loss(x: torch.Tensor, x_hat: torch.Tensor, z: torch.Tensor, l1_coef: float) -> dict[str, torch.Tensor]:
    mse = F.mse_loss(x_hat, x)
    l1 = z.abs().mean()
    loss = mse + float(l1_coef) * l1
    return {"loss": loss, "mse": mse, "l1": l1}


def save_sae_checkpoint(
    path: str | Path,
    model: ReLUSparseAutoencoder,
    mean: torch.Tensor,
    std: torch.Tensor,
    config: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "input_dim": model.input_dim,
        "latent_dim": model.latent_dim,
        "feature_mean": mean.detach().cpu(),
        "feature_std": std.detach().cpu(),
        "config": config,
        "metadata": metadata or {},
    }
    torch.save(payload, path)


def load_sae_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> tuple[ReLUSparseAutoencoder, torch.Tensor, torch.Tensor, dict[str, Any]]:
    try:
        payload = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location=map_location)
    model = ReLUSparseAutoencoder(input_dim=int(payload["input_dim"]), latent_dim=int(payload["latent_dim"]))
    model.load_state_dict(payload["model_state_dict"])
    mean = payload["feature_mean"].float()
    std = payload["feature_std"].float()
    return model, mean, std, payload
