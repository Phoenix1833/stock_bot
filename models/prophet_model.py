import logging
import pandas as pd
import numpy as np
from prophet import Prophet
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from typing import Dict, Any, Optional

# Глушим логи cmdstanpy и prophet
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)

class ProphetModel:
    def __init__(self, forecast_horizon_days: int = 30):
        self.forecast_horizon = forecast_horizon_days
        self.model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False, # Для акций daily (внутри дня) обычно не нужно, если данные дневные
            interval_width=0.95,
        )
        self.is_fitted = False
        self.train_df: Optional[pd.DataFrame] = None
        self.test_df: Optional[pd.DataFrame] = None
        self.full_df: Optional[pd.DataFrame] = None # Храним все данные

    def _prepare_prophet_df(self, series: pd.Series) -> pd.DataFrame:
        """Преобразует Series в формат Prophet: колонки ds (дата), y (значение)."""
        df = series.reset_index()
        # Предполагаем, что индекс или первая колонка - дата
        if 'Date' in df.columns:
            df = df.rename(columns={'Date': 'ds', series.name: 'y'})
        else:
            # Fallback
            df.columns = ["ds", "y"]
            
        df["ds"] = pd.to_datetime(df["ds"])
        # Удаляем таймзону, если есть, Prophet иногда ругается
        df["ds"] = df["ds"].dt.tz_localize(None) 
        return df

    def fit(self, series: pd.Series) -> None:
        df = self._prepare_prophet_df(series)
        self.full_df = df.copy()

        # Разделение на train/test (оставим последние `forecast_horizon_days` для теста)
        split_idx = len(df) - self.forecast_horizon
        if split_idx <= 10:
             # Если данных очень мало, отдаем на train почти всё, кроме пары дней
             split_idx = len(df) - 2

        self.train_df = df.iloc[:split_idx].copy()
        self.test_df = df.iloc[split_idx:].copy()

        # Обучаем ТОЛЬКО на train части для честной валидации
        self.model.fit(self.train_df)
        self.is_fitted = True

    def evaluate(self) -> Dict[str, Any]:
        if not self.is_fitted:
            raise ValueError("Модель не обучена!")

        # Прогнозируем на период теста
        # Нам нужны даты из test_df
        future_test = self.test_df[["ds"]].copy()
        forecast_test = self.model.predict(future_test)

        y_true = self.test_df["y"].values
        y_pred = forecast_test["yhat"].values

        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mape = mean_absolute_percentage_error(y_true, y_pred) * 100

        return {
            "model_name": "Prophet",
            "rmse": rmse,
            "mape": mape,
            "y_pred": y_pred,
            "y_true": y_true,
        }

    def forecast(self, steps: int = 30) -> np.ndarray:
        """
        Строит прогноз на будущее.
        ВАЖНО: Так как модель обучена на train (без test), 
        простой make_future_dataframe продолжит от конца train.
        Это создаст наложение на период test.
        
        Нам нужно получить прогноз, который идет ПОСЛЕ всех известных данных (full_df).
        """
        if not self.is_fitted or self.full_df is None:
            raise ValueError("Модель не обучена!")

        # Последняя известная дата вообще (включая test часть)
        last_date = self.full_df["ds"].max()
        
        # Создаем даты будущего, начиная со следующего дня после last_date
        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1), 
            periods=steps, 
            freq="D"
        )
        future_df = pd.DataFrame({"ds": future_dates})

        # Prophet умеет предсказывать для любых дат, даже если они далеко от обучающей выборки
        forecast = self.model.predict(future_df)
        
        return forecast["yhat"].values
