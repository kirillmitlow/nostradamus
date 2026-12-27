"""LSTM model architectures used in Nostradamus (v2 legacy and v3 production)."""

import torch
import torch.nn as nn


class GaussianNoise(nn.Module):
    """Adds Gaussian noise to input tensors during training only."""

    def __init__(self, std: float = 0.02):
        super().__init__()
        self.std = std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            return x + torch.randn_like(x) * self.std
        return x


class LSTMModelV3(nn.Module):
    """Production architecture matching backend/weights/weight.pth and archive model_test_v3.pth.

    1-layer LSTM (hidden_size=64) with GaussianNoise(std=0.02) and direct linear head (64 -> 14).
    """

    def __init__(
        self,
        input_size: int = 24,
        hidden_size: int = 64,
        num_layers: int = 1,
        forecast_horizon: int = 14,
        noise_std: float = 0.02,
    ):
        super().__init__()
        self.noise = GaussianNoise(std=noise_std)
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.0,
        )
        self.fc = nn.Linear(hidden_size, forecast_horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.noise(x)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class LegacyLSTMModelV2(nn.Module):
    """Earlier archive architecture matching model.pth, model_test_v2.pth, actual/model_v1|v2.pth.

    2-layer LSTM (hidden_size=128, dropout=0.2) with 2-layer MLP head (128 -> 64 -> 14).
    """

    def __init__(
        self,
        input_size: int = 24,
        hidden_size: int = 128,
        num_layers: int = 2,
        forecast_horizon: int = 14,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, forecast_horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])
