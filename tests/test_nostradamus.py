from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.main import app
from backend.services.predictor import Predictor
from backend.services.preprocess import FEATURE_COLUMNS, Preprocessor
from ml.evaluate import (
    compute_metrics,
    evaluate_dataframe,
    moving_average_forecast,
    seasonal_naive_forecast,
)

MODEL_PATH = REPO_ROOT / "backend" / "weights" / "weight.pth"
TEST_CSV = REPO_ROOT / "test_data" / "test.csv"
TEST_XLSX = REPO_ROOT / "test_data" / "test.xlsx"
EVAL_ROSSMANN_CSV = REPO_ROOT / "ml" / "data" / "eval_store1_rossmann.csv"


def test_preprocess_produces_expected_tensor_shape_and_features():
    preprocessor = Preprocessor()
    x_tensor, scaler, df = preprocessor.get_tensor_from_csv(TEST_CSV)

    assert x_tensor.shape == (1, 30, 24)
    assert x_tensor.dtype == torch.float32
    assert len(FEATURE_COLUMNS) == 24
    assert len(df) == 30
    assert df["Date"].is_monotonic_increasing
    assert float(x_tensor[0, :, 0].min()) >= -1e-6
    assert float(x_tensor[0, :, 0].max()) <= 1.0 + 1e-6
    assert scaler.data_max_[0] == float(df["Sales"].max())


def test_preprocess_validates_exact_30_days_and_required_columns(tmp_path: Path):
    preprocessor = Preprocessor()

    short_df = pd.read_csv(TEST_CSV).iloc[:20]
    short_path = tmp_path / "short.csv"
    short_df.to_csv(short_path, index=False)
    with pytest.raises(ValueError, match="30 дней"):
        preprocessor.get_tensor_from_csv(short_path)

    missing_col_df = pd.read_csv(TEST_CSV).drop(columns=["Promo"])
    missing_col_path = tmp_path / "missing_col.csv"
    missing_col_df.to_csv(missing_col_path, index=False)
    with pytest.raises(ValueError, match="Promo"):
        preprocessor.get_tensor_from_csv(missing_col_path)


def test_lstm_inference_on_test_csv_and_xlsx():
    preprocessor = Preprocessor()
    predictor = Predictor(MODEL_PATH)

    x_csv, scaler_csv, _ = preprocessor.get_tensor_from_csv(TEST_CSV)
    preds_csv = predictor.get_predict(x_csv, scaler_csv)

    x_xlsx, scaler_xlsx, _ = preprocessor.get_tensor_from_csv(TEST_XLSX)
    preds_xlsx = predictor.get_predict(x_xlsx, scaler_xlsx)

    assert len(preds_csv) == 14
    assert all(isinstance(v, int) for v in preds_csv)
    assert all(np.isfinite(v) for v in preds_csv)
    assert preds_csv == preds_xlsx


def test_evaluate_compares_lstm_against_baselines():
    df = pd.read_csv(EVAL_ROSSMANN_CSV)
    history = df.iloc[:30].copy()
    history["Date"] = pd.to_datetime(history["Date"])

    naive = seasonal_naive_forecast(history, horizon=14)
    ma = moving_average_forecast(history, horizon=14)
    assert len(naive) == 14
    assert len(ma) == 14
    assert np.all(ma == ma[0])

    zero_err = compute_metrics(np.array([100, 0, 200]), np.array([100, 0, 200]))
    assert zero_err == {"mae": 0.0, "rmse": 0.0, "smape": 0.0}

    report = evaluate_dataframe(df, Predictor(MODEL_PATH), Preprocessor())
    assert report["n_windows"] == 1
    assert report["n_points"] == 14
    for model_key in ("lstm_sunday_zero", "lstm_raw", "seasonal_naive_7d", "moving_avg_7d"):
        metrics = report["metrics"][model_key]["all_days"]
        assert metrics["mae"] >= 0
        assert metrics["rmse"] >= metrics["mae"]
        assert 0 <= metrics["smape"] <= 200


def test_fastapi_smoke_health_and_predict():
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["model_exists"] is True

    with open(TEST_CSV, "rb") as f:
        response = client.post(
            "/api/v1/forecast/predict",
            files={"file": ("test.csv", f, "text/csv")},
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "success"
    assert len(payload["chart_data"]["historical"]) == 30
    assert len(payload["chart_data"]["forecast"]) == 14
    assert len(payload["table_data"]) == 14
    assert "expected_total_volume" in payload["metrics"]

    # Sundays in forecast (2015-07-05 and 2015-07-12) must be zeroed out
    forecast_by_date = {item["date"]: item["value"] for item in payload["chart_data"]["forecast"]}
    assert forecast_by_date["2015-07-05"] == 0
    assert forecast_by_date["2015-07-12"] == 0

    bad = client.post(
        "/api/v1/forecast/predict",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert bad.status_code == 422
