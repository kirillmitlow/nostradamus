"""Reproducible preprocessing and sliding-window builder for Nostradamus LSTM training."""

import argparse
from datetime import timedelta
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import torch

BASE_COLUMNS = ["Store", "Date", "Sales", "Open", "Promo", "StateHoliday", "SchoolHoliday"]
FEATURE_COLUMNS = (
    ["Sales", "Open", "Promo", "StateHoliday", "SchoolHoliday"]
    + [f"DayOfWeek_{day}" for day in range(1, 8)]
    + [f"Month_{month}" for month in range(1, 13)]
)


class Preprocess:
    def __init__(self, path_input: str | Path, path_output_dir: str | Path):
        self.path_input = Path(path_input)
        self.path_output_dir = Path(path_output_dir)
        self.path_output_dir.mkdir(parents=True, exist_ok=True)

    def prepare_features(self, is_save_scalers: bool = False) -> pd.DataFrame:
        data = pd.read_csv(self.path_input, dtype={"StateHoliday": str})

        data["Date"] = pd.to_datetime(data["Date"])
        data = data.dropna(subset=["Date", "Sales"])
        data["Sales"] = data["Sales"].clip(lower=0)
        data = data.set_index("Date")

        data_clean = []
        for store_id, group in data.groupby("Store"):
            group_resampled = group.resample("D").asfreq()
            group_resampled["Store"] = store_id
            group_resampled["Sales"] = group_resampled["Sales"].fillna(0)
            group_resampled["Open"] = group_resampled["Open"].fillna(0)
            group_resampled["Promo"] = group_resampled["Promo"].fillna(0)
            group_resampled["StateHoliday"] = group_resampled["StateHoliday"].fillna("0")
            group_resampled["SchoolHoliday"] = group_resampled["SchoolHoliday"].fillna(0)
            data_clean.append(group_resampled)

        data = pd.concat(data_clean).reset_index()

        # Clip store-level extreme spikes at the 99th percentile
        upper_limits = data.groupby("Store")["Sales"].transform(lambda x: x.quantile(0.99))
        data["Sales"] = np.where(data["Sales"] > upper_limits, upper_limits, data["Sales"])

        data["DayOfWeek"] = data["Date"].dt.day_of_week + 1
        data["Month"] = data["Date"].dt.month
        data = data.sort_values(["Store", "Date"]).reset_index(drop=True)
        data["StateHoliday"] = data["StateHoliday"].astype(str).apply(lambda x: 0 if x == "0" else 1)

        scalers = {}
        scaled_sales = np.zeros(len(data), dtype=np.float64)
        for store_id, group_df in data.groupby("Store"):
            scaler = MinMaxScaler()
            idx = group_df.index
            scaled_sales[idx] = scaler.fit_transform(group_df[["Sales"]]).flatten()
            scalers[store_id] = scaler

        data["Sales"] = scaled_sales

        # Explicit one-hot encoding guarantees all 24 features even for short date ranges
        for day in range(1, 8):
            data[f"DayOfWeek_{day}"] = (data["DayOfWeek"] == day).astype(int)
        for month in range(1, 13):
            data[f"Month_{month}"] = (data["Month"] == month).astype(int)

        if is_save_scalers:
            with open(self.path_output_dir / "scalers.pkl", "wb") as file:
                pickle.dump(scalers, file)

        return data[["Store", "Date"] + FEATURE_COLUMNS]

    def get_sliding_windows(
        self,
        df: pd.DataFrame,
        hist_window: int = 30,
        forecast_window: int = 14,
    ) -> tuple[np.ndarray, np.ndarray]:
        x, y = [], []
        for _, group in df.groupby("Store"):
            features = group[FEATURE_COLUMNS].values
            max_start = len(features) - hist_window - forecast_window + 1
            for i in range(max(0, max_start)):
                x_window = features[i : i + hist_window, :]
                y_window = features[i + hist_window : i + hist_window + forecast_window, 0]
                x.append(x_window)
                y.append(y_window)

        if not x:
            return (
                np.empty((0, hist_window, len(FEATURE_COLUMNS)), dtype=np.float32),
                np.empty((0, forecast_window), dtype=np.float32),
            )

        return np.array(x, dtype=np.float32), np.array(y, dtype=np.float32)

    def generate_and_save_tensors(
        self,
        split_date_str: str = "2015-06-01",
        hist_window: int = 30,
        forecast_window: int = 14,
    ) -> tuple[Path, Path]:
        df = self.prepare_features(is_save_scalers=True)

        split_date = pd.to_datetime(split_date_str)
        history_offset = split_date - timedelta(days=hist_window)

        train_df = df[df["Date"] < split_date].copy()
        test_df = df[df["Date"] >= history_offset].copy()

        x_train, y_train = self.get_sliding_windows(
            train_df, hist_window=hist_window, forecast_window=forecast_window
        )
        x_test, y_test = self.get_sliding_windows(
            test_df, hist_window=hist_window, forecast_window=forecast_window
        )

        train_path = self.path_output_dir / "train_windows_v2.pt"
        test_path = self.path_output_dir / "test_windows_v2.pt"
        torch.save({"X": torch.tensor(x_train), "y": torch.tensor(y_train)}, train_path)
        torch.save({"X": torch.tensor(x_test), "y": torch.tensor(y_test)}, test_path)
        return train_path, test_path


def parse_args() -> argparse.Namespace:
    default_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Preprocess sales CSV into LSTM sliding-window tensors.")
    parser.add_argument(
        "--input",
        type=Path,
        default=default_root / "data" / "raw" / "train.csv",
        help="Path to raw Rossmann-format train.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_root / "data" / "processed",
        help="Directory for processed .pt tensors and scalers.pkl",
    )
    parser.add_argument(
        "--split-date",
        type=str,
        default="2015-06-01",
        help="Temporal train/test split cutoff date (YYYY-MM-DD)",
    )
    parser.add_argument("--hist-window", type=int, default=30)
    parser.add_argument("--forecast-window", type=int, default=14)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    processor = Preprocess(args.input, args.output_dir)
    train_path, test_path = processor.generate_and_save_tensors(
        split_date_str=args.split_date,
        hist_window=args.hist_window,
        forecast_window=args.forecast_window,
    )
    print(f"Saved train windows to: {train_path}")
    print(f"Saved test windows to:  {test_path}")
