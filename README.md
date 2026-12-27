# Nostradamus

Веб-приложение и ML-пайплайн для прогнозирования продаж магазина на 14 дней по истории за 30 дней (формат Rossmann Store Sales).

Командный учебный проект: я руководил командой, делал предобработку, обучение и валидацию LSTM-модели, а также Python-интерфейс инференса. Бэкенд на FastAPI и фронтенд на React делали Евгений и Роман, тестирование — Эльвира.

## Возможности

- Загрузка CSV или XLSX ровно с 30 днями истории (`Date`, `Sales`, `Open`, `Promo`, `StateHoliday`, `SchoolHoliday`).
- Построение 24 признаков на каждый день (`Sales_Scaled`, календарные и промо-флаги, one-hot дня недели и месяца).
- Прогноз на 14 дней через 1-слойную модель `LSTMModelV3` (PyTorch CPU, 23 950 параметров) с бизнес-правилом `Sunday = 0`.
- Веб-интерфейс с графиком и сводкой, плюс скрипт `ml/evaluate.py` для сравнения с сезонными бейзлайнами.

## Структура

- `backend/` — FastAPI (`/health`, `POST /api/v1/forecast/predict`), препроцессинг и веса `backend/weights/weight.pth`.
- `frontend/` — интерфейс на React 18 (Recharts, Axios).
- `ml/` — `model.py`, `preprocess.py`, `train.py`, `evaluate.py` и тестовые срезы `ml/data/`.
- `test_data/` — примеры входных файлов (`test.csv`, `test.xlsx`).
- `tests/` — автотесты препроцессинга, инференса, бейзлайнов и API.

## Оценка качества

На доступном реальном 44-дневном срезе Store 1 (`ml/data/eval_store1_rossmann.csv`, 14-дневное окно):

| Модель | MAE | RMSE | sMAPE% |
| --- | ---: | ---: | ---: |
| LSTM (`Sunday=0`) | **466.71** | **619.81** | **10.73** |
| Open-Day MA (7d, `Sun=0`) | 545.29 | 662.29 | 12.34 |
| Seasonal Naive (last 7d) | 827.29 | 1082.73 | 19.04 |

На синтетических рядах (`eval_store1_synthetic.csv` и `synthetic_multi_5stores_74d`) простые 7-дневные бейзлайны работают лучше LSTM (`sMAPE 7.62–9.69%` против `10.74–13.06%`).

## Запуск и тесты

```bash
pip install -r requirements-dev.txt
pytest -v
python ml/evaluate.py --include-synthetic-multi
```

Backend:

```bash
cd backend
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Frontend:

```bash
cd frontend
npm install && npm start
```

Либо всё сразу через `docker compose up --build` (API на `:8000`, UI на `:3000`).

## Ограничения

- Полный `train.csv` датасета Rossmann в репозитории отсутствует, поэтому оценка посчитана на одном реальном 44-дневном срезе и синтетике.
- В исходном `ml/preprocess.py` `MinMaxScaler` обучался на всей истории магазина до разбиения по `split_date`, а на инференсе масштабируется заново по 30-дневному окну.
- API не получает календарь будущих праздников и промо на горизонте +1..+14 дней.
