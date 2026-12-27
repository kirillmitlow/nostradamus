"""Reproducible training script for the Nostradamus LSTM v3 model (from archive train_2.py)."""

import argparse
import copy
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

try:
    from ml.model import LSTMModelV3
except ImportError:
    from model import LSTMModelV3


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_model(
    data_dir: Path,
    output_path: Path,
    epochs: int = 50,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 5,
    hidden_size: int = 64,
    num_layers: int = 1,
    noise_std: float = 0.02,
    seed: int = 42,
) -> float:
    set_seed(seed)
    device = torch.device("cpu")

    train_data = torch.load(data_dir / "train_windows_v2.pt", map_location=device, weights_only=True)
    test_data = torch.load(data_dir / "test_windows_v2.pt", map_location=device, weights_only=True)

    x_train, y_train = train_data["X"], train_data["y"]
    x_test, y_test = test_data["X"], test_data["y"]

    if len(x_train) == 0 or len(x_test) == 0:
        raise ValueError("Train or test window tensors are empty. Check input data and split date.")

    train_loader = DataLoader(TensorDataset(x_train, y_train), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=batch_size, shuffle=False)

    input_size = x_train.shape[2]
    forecast_horizon = y_train.shape[1]
    model = LSTMModelV3(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        forecast_horizon=forecast_horizon,
        noise_std=noise_std,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_loss = float("inf")
    epochs_no_improve = 0
    best_model_wts = copy.deepcopy(model.state_dict())

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(x_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * x_batch.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x_batch, y_batch in test_loader:
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                outputs = model(x_batch)
                loss = criterion(outputs, y_batch)
                val_loss += loss.item() * x_batch.size(0)
        val_loss /= len(test_loader.dataset)

        print(f"Epoch [{epoch + 1}/{epochs}] | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_wts = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch + 1}.")
                break

    model.load_state_dict(best_model_wts)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_path)
    print(f"Best model saved to: {output_path} (best val MSE: {best_val_loss:.6f})")
    return best_val_loss


def parse_args() -> argparse.Namespace:
    default_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train Nostradamus LSTM v3 model.")
    parser.add_argument("--data-dir", type=Path, default=default_root / "data" / "processed")
    parser.add_argument("--output", type=Path, default=default_root / "data" / "processed" / "model_test_v3.pth")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--noise-std", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_model(
        data_dir=args.data_dir,
        output_path=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        noise_std=args.noise_std,
        seed=args.seed,
    )
