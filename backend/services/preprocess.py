import torch
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

REQUIRED_COLUMNS = ["Date", "Sales", "Open", "Promo", "StateHoliday", "SchoolHoliday"]
HISTORY_WINDOW = 30
FEATURE_COLUMNS = (
    ["Sales_Scaled", "Open", "Promo", "StateHoliday", "SchoolHoliday"]
    + [f"DayOfWeek_{day}" for day in range(1, 8)]
    + [f"Month_{month}" for month in range(1, 13)]
)


class Preprocessor:
    def __init__(self):
        pass

    def get_tensor_from_csv(self, file_obj):
        if str(file_obj).lower().endswith(".xlsx"):
            df = pd.read_excel(file_obj)
        else:
            df = pd.read_csv(file_obj)

        missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Отсутствуют обязательные колонки: {', '.join(missing_cols)}")

        if len(df) != HISTORY_WINDOW:
            raise ValueError(f"Файл должен содержать ровно {HISTORY_WINDOW} дней данных")

        df = df.copy()
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").reset_index(drop=True)

        scaler = MinMaxScaler()
        df["Sales_Scaled"] = scaler.fit_transform(df[["Sales"]])

        df["StateHoliday"] = df["StateHoliday"].astype(str).apply(lambda x: 0 if x == "0" else 1)
        df["Month"] = df["Date"].dt.month
        df["DayOfWeek"] = df["Date"].dt.day_of_week + 1

        for day in range(1, 8):
            df[f"DayOfWeek_{day}"] = (df["DayOfWeek"] == day).astype(int)

        for month in range(1, 13):
            df[f"Month_{month}"] = (df["Month"] == month).astype(int)

        x_array = df[FEATURE_COLUMNS].values
        x_tensor = torch.tensor(x_array, dtype=torch.float32).unsqueeze(0)

        return x_tensor, scaler, df
