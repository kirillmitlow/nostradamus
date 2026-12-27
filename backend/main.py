from datetime import datetime, timedelta
import os
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

try:
    from services.preprocess import Preprocessor
    from services.predictor import Predictor
except ImportError:
    from backend.services.preprocess import Preprocessor
    from backend.services.predictor import Predictor

BASE_PATH = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_PATH / "weights" / "weight.pth"

DEFAULT_CORS_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


def _get_cors_origins() -> list[str]:
    env_origins = os.getenv("CORS_ORIGINS", "").strip()
    if not env_origins:
        return DEFAULT_CORS_ORIGINS
    return [origin.strip() for origin in env_origins.split(",") if origin.strip()]


def _get_model_path() -> Path:
    env_path = os.getenv("MODEL_PATH", "").strip()
    if env_path:
        path = Path(env_path)
        if not path.is_absolute():
            repo_relative = BASE_PATH.parent / path
            if repo_relative.exists():
                return repo_relative
        return path
    return DEFAULT_MODEL_PATH


def _get_upload_dir() -> Path:
    env_dir = os.getenv("UPLOAD_DIR", "").strip()
    return Path(env_dir) if env_dir else Path("uploads")


app = FastAPI(title="Nostradamus Sales Forecasting API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    print(f"\n[{datetime.now().isoformat()}] {request.method} {request.url.path}")
    response = await call_next(request)
    return response


class SuccessResponse(BaseModel):
    status: str = "success"
    message: str


@app.get("/health")
async def health_check():
    model_file = _get_model_path()
    return {
        "status": "ok",
        "version": "1.0.0",
        "model_path": model_file.name,
        "model_exists": model_file.exists(),
    }


@app.post("/api/v1/forecast/predict")
async def predict_sales(file: UploadFile = File(...)):
    filename = Path(file.filename or "").name
    print(f"POST /api/v1/forecast/predict - File: {filename}")

    if not filename or not (filename.lower().endswith(".csv") or filename.lower().endswith(".xlsx")):
        raise HTTPException(
            status_code=422,
            detail="Файл не прикреплен или имеет неподдерживаемый формат (ожидается .csv или .xlsx)",
        )

    upload_dir = _get_upload_dir()
    upload_dir.mkdir(parents=True, exist_ok=True)

    file_path: Path | None = None
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        safe_filename = f"{timestamp}_{filename}"
        file_path = upload_dir / safe_filename

        content = await file.read()
        with open(file_path, "wb") as f:
            f.write(content)

        preprocessor = Preprocessor()
        x_tensor, scaler, df = preprocessor.get_tensor_from_csv(file_path)

        model_file = _get_model_path()
        if not model_file.exists():
            raise HTTPException(
                status_code=500,
                detail=f"Файл весов модели не найден: {model_file.name}",
            )

        predictor = Predictor(model_file)
        forecast_values = predictor.get_predict(x_tensor, scaler)

    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Ошибка обработки файла: {str(e)}")
    finally:
        if file_path is not None and file_path.exists():
            file_path.unlink(missing_ok=True)

    historical = []
    for _, row in df.iterrows():
        historical.append({
            "date": row["Date"].strftime("%Y-%m-%d"),
            "value": int(row["Sales"]),
        })

    last_date = df["Date"].iloc[-1]
    forecast = []
    for i, val in enumerate(forecast_values):
        date = last_date + timedelta(days=i + 1)

        if date.weekday() == 6:
            val = 0

        forecast.append({
            "date": date.strftime("%Y-%m-%d"),
            "value": val,
        })

    table_data = [
        {"date": item["date"], "type": "forecast", "value": item["value"]}
        for item in forecast
    ]

    total_volume = sum(item["value"] for item in forecast)
    avg_daily = total_volume / len(forecast) if forecast else 0

    peak_day = max(forecast, key=lambda x: x["value"]) if forecast else {"date": "", "value": 0}
    peak_index = forecast.index(peak_day) if forecast else 0

    response = {
        "status": "success",
        "metrics": {
            "expected_total_volume": round(total_volume, 2),
            "average_daily_quantity": round(avg_daily, 2),
            "peak_day": {
                "day_index": peak_index,
                "date": peak_day["date"],
                "value": peak_day["value"],
            },
        },
        "chart_data": {
            "historical": historical,
            "forecast": forecast,
        },
        "table_data": table_data,
    }

    return response


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
