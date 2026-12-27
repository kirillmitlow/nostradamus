"""Evaluate Nostradamus LSTM model against simple seasonal and moving-average baselines.

IMPORTANT:
The full Rossmann training dataset (`train.csv`) is not included in the repository.
By default this script evaluates on:
1. `ml/data/eval_store1_rossmann.csv` (44-day held-out slice of Store 1, 2015-06-01..2015-07-14),
2. `ml/data/eval_store1_synthetic.csv` (44-day synthetic demo series whose first 30 days match `test_data/test.csv`),
3. Optionally (`--include-synthetic-multi`), a deterministically generated multi-window synthetic benchmark.
"""

import argparse
from datetime import timedelta
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.services.predictor import Predictor
from backend.services.preprocess import HISTORY_WINDOW, Preprocessor

FORECAST_HORIZON = 14


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, and sMAPE (%) arrays of equal shape."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    diff = yt - yp

    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))

    denom = np.abs(yt) + np.abs(yp)
    smape_terms = np.zeros_like(denom, dtype=np.float64)
    np.divide(2.0 * np.abs(diff), denom, out=smape_terms, where=denom != 0)
    smape = float(100.0 * np.mean(smape_terms))

    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "smape": round(smape, 2),
    }


def apply_sunday_rule(values: list[int] | np.ndarray, start_date: pd.Timestamp) -> np.ndarray:
    """Zero out Sunday predictions, matching backend/main.py post-processing."""
    result = []
    for i, val in enumerate(values):
        forecast_date = start_date + timedelta(days=i + 1)
        result.append(0 if forecast_date.weekday() == 6 else int(val))
    return np.asarray(result, dtype=np.int64)


def seasonal_naive_forecast(history_df: pd.DataFrame, horizon: int = FORECAST_HORIZON) -> np.ndarray:
    """Repeat the last 7 historical days, aligned by day of week."""
    last_week = history_df["Sales"].iloc[-7:].to_numpy(dtype=np.float64)
    preds = [round(last_week[i % 7]) for i in range(horizon)]
    return np.asarray(preds, dtype=np.int64)


def moving_average_forecast(
    history_df: pd.DataFrame,
    horizon: int = FORECAST_HORIZON,
    window: int = 7,
) -> np.ndarray:
    """Constant forecast equal to the mean of the last `window` historical days."""
    mean_val = round(float(history_df["Sales"].iloc[-window:].mean()))
    return np.full(horizon, mean_val, dtype=np.int64)


def open_day_moving_average_forecast(
    history_df: pd.DataFrame,
    horizon: int = FORECAST_HORIZON,
    window: int = 7,
) -> np.ndarray:
    """Mean of open days in the last `window` days, with Sunday forced to 0."""
    recent = history_df.iloc[-window:]
    open_sales = recent.loc[recent["Open"] == 1, "Sales"]
    mean_val = round(float(open_sales.mean())) if len(open_sales) > 0 else 0
    last_date = history_df["Date"].iloc[-1]
    return apply_sunday_rule([mean_val] * horizon, last_date)


def predict_lstm_window(
    history_df: pd.DataFrame,
    predictor: Predictor,
    preprocessor: Preprocessor,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the exact backend preprocessor + LSTM predictor on a 30-day DataFrame."""
    with tempfile.NamedTemporaryFile(suffix=".csv", mode="w", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        history_df.to_csv(tmp_path, index=False)

    try:
        x_tensor, scaler, processed_df = preprocessor.get_tensor_from_csv(tmp_path)
        raw_preds = np.asarray(predictor.get_predict(x_tensor, scaler), dtype=np.int64)
        last_date = processed_df["Date"].iloc[-1]
        sunday_preds = apply_sunday_rule(raw_preds, last_date)
        return raw_preds, sunday_preds
    finally:
        tmp_path.unlink(missing_ok=True)


def evaluate_dataframe(
    df: pd.DataFrame,
    predictor: Predictor,
    preprocessor: Preprocessor,
    hist_window: int = HISTORY_WINDOW,
    horizon: int = FORECAST_HORIZON,
) -> dict:
    """Evaluate all models on a single chronological store series using sliding windows."""
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Store", "Date"]).reset_index(drop=True)

    y_true_all: list[np.ndarray] = []
    preds_all: dict[str, list[np.ndarray]] = {
        "lstm_sunday_zero": [],
        "lstm_raw": [],
        "seasonal_naive_7d": [],
        "moving_avg_7d": [],
        "open_moving_avg_7d": [],
    }

    for _, group in df.groupby("Store"):
        group = group.sort_values("Date").reset_index(drop=True)
        n_windows = len(group) - hist_window - horizon + 1
        if n_windows <= 0:
            raise ValueError(
                f"Need at least {hist_window + horizon} rows per store, got {len(group)}"
            )

        for start in range(n_windows):
            history = group.iloc[start : start + hist_window].copy()
            future = group.iloc[start + hist_window : start + hist_window + horizon].copy()
            y_true = future["Sales"].to_numpy(dtype=np.int64)

            lstm_raw, lstm_sunday = predict_lstm_window(history, predictor, preprocessor)

            y_true_all.append(y_true)
            preds_all["lstm_raw"].append(lstm_raw)
            preds_all["lstm_sunday_zero"].append(lstm_sunday)
            preds_all["seasonal_naive_7d"].append(seasonal_naive_forecast(history, horizon=horizon))
            preds_all["moving_avg_7d"].append(moving_average_forecast(history, horizon=horizon))
            preds_all["open_moving_avg_7d"].append(
                open_day_moving_average_forecast(history, horizon=horizon)
            )

    y_true_flat = np.concatenate(y_true_all)
    open_mask = y_true_flat > 0

    results = {}
    for name, chunks in preds_all.items():
        y_pred_flat = np.concatenate(chunks)
        results[name] = {
            "all_days": compute_metrics(y_true_flat, y_pred_flat),
            "open_days": compute_metrics(y_true_flat[open_mask], y_pred_flat[open_mask])
            if np.any(open_mask)
            else None,
        }

    return {
        "n_windows": len(y_true_all),
        "n_points": int(len(y_true_flat)),
        "n_open_points": int(np.sum(open_mask)),
        "metrics": results,
    }


def generate_synthetic_multi_store(
    n_stores: int = 5,
    n_days: int = 74,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a deterministic synthetic multi-store retail series with weekly + promo seasonality."""
    rng = np.random.default_rng(seed)
    start_date = pd.Timestamp("2015-05-01")
    rows = []

    for store_id in range(1, n_stores + 1):
        base_level = rng.uniform(3500, 7500)
        weekday_mult = np.array([1.05, 0.98, 1.00, 0.96, 1.08, 0.90, 0.0])

        for day_idx in range(n_days):
            date = start_date + timedelta(days=day_idx)
            dow = date.weekday()  # 0=Mon .. 6=Sun
            is_open = 0 if dow == 6 else 1
            # Bi-weekly promo on Mon-Fri
            week_num = day_idx // 7
            promo = 1 if (week_num % 2 == 0 and dow < 5) else 0

            if is_open == 0:
                sales = 0
            else:
                promo_boost = 1.22 if promo else 1.0
                noise = rng.normal(0.0, 0.05)
                sales = max(0, int(round(base_level * weekday_mult[dow] * promo_boost * (1.0 + noise))))

            rows.append({
                "Store": store_id,
                "DayOfWeek": dow + 1,
                "Date": date.strftime("%Y-%m-%d"),
                "Sales": sales,
                "Open": is_open,
                "Promo": promo,
                "StateHoliday": "0",
                "SchoolHoliday": 0,
            })

    return pd.DataFrame(rows)


DISPLAY_NAMES = {
    "lstm_sunday_zero": "LSTM (backend, Sunday=0)",
    "lstm_raw": "LSTM (raw)",
    "seasonal_naive_7d": "Seasonal Naive (last 7d)",
    "open_moving_avg_7d": "Open-Day MA (7d, Sun=0)",
    "moving_avg_7d": "Moving Average (7d)",
}


def print_report(label: str, report: dict) -> None:
    print(f"\n=== {label} ===")
    print(
        f"Windows: {report['n_windows']} | Total days: {report['n_points']} "
        f"| Open days (Sales > 0): {report['n_open_points']}"
    )
    print(
        f"{'Model':<28} {'MAE':>9} {'RMSE':>9} {'sMAPE%':>9} "
        f"| {'MAE(open)':>10} {'RMSE(open)':>10} {'sMAPE%(open)':>12}"
    )
    print("-" * 96)
    for key in [
        "lstm_sunday_zero",
        "lstm_raw",
        "seasonal_naive_7d",
        "open_moving_avg_7d",
        "moving_avg_7d",
    ]:
        all_m = report["metrics"][key]["all_days"]
        open_m = report["metrics"][key]["open_days"]
        print(
            f"{DISPLAY_NAMES[key]:<28} "
            f"{all_m['mae']:>9.2f} {all_m['rmse']:>9.2f} {all_m['smape']:>9.2f} "
            f"| {open_m['mae']:>10.2f} {open_m['rmse']:>10.2f} {open_m['smape']:>12.2f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Nostradamus LSTM vs baselines.")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=REPO_ROOT / "backend" / "weights" / "weight.pth",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        nargs="*",
        default=[
            REPO_ROOT / "ml" / "data" / "eval_store1_rossmann.csv",
            REPO_ROOT / "ml" / "data" / "eval_store1_synthetic.csv",
        ],
        help="44+ day CSV files with columns Store, Date, Sales, Open, Promo, StateHoliday, SchoolHoliday",
    )
    parser.add_argument(
        "--include-synthetic-multi",
        action="store_true",
        help="Also evaluate on a deterministic 5-store x 74-day synthetic dataset.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save evaluation metrics as JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    predictor = Predictor(args.model_path)
    preprocessor = Preprocessor()

    all_reports = {}
    for csv_path in args.csv:
        df = pd.read_csv(csv_path)
        report = evaluate_dataframe(df, predictor, preprocessor)
        all_reports[csv_path.name] = report
        print_report(csv_path.name, report)

    if args.include_synthetic_multi:
        synth_df = generate_synthetic_multi_store(n_stores=5, n_days=74, seed=42)
        report = evaluate_dataframe(synth_df, predictor, preprocessor)
        all_reports["synthetic_multi_5stores_74d"] = report
        print_report("synthetic_multi_5stores_74d (5 stores x 74 days, seed=42)", report)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(all_reports, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved JSON report to: {args.json_out}")


if __name__ == "__main__":
    main()
