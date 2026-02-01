import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from typing import Dict, Any, Optional


class RandomForestLagModel:
    def __init__(self, n_lags: int = 10, n_estimators: int = 100):
        self.n_lags = n_lags
        self.model = RandomForestRegressor(n_estimators=n_estimators, random_state=42, n_jobs=-1)
        self.is_fitted = False
        self.X_test: Optional[pd.DataFrame] = None
        self.y_test: Optional[pd.Series] = None

    def _create_lag_features(self, series: pd.Series) -> pd.DataFrame:
        """Создаёт датафрейм с лаговыми признаками."""
        if len(series) <= self.n_lags:
             raise ValueError(f"Длина ряда ({len(series)}) меньше количества лагов ({self.n_lags})")

        df = pd.DataFrame({"target": series})
        for lag in range(1, self.n_lags + 1):
            df[f"lag_{lag}"] = df["target"].shift(lag)
        
        # Удаляем строки с NaN, которые появились из-за shift
        df.dropna(inplace=True)
        return df

    def fit(self, series: pd.Series) -> None:
        df = self._create_lag_features(series)
        
        # Признаки и целевая переменная
        feature_cols = [f"lag_{i}" for i in range(1, self.n_lags + 1)]
        X = df[feature_cols]
        y = df["target"]

        # Разделим на train/test (80/20)
        # Убедимся, что test имеет хотя бы несколько точек
        split_idx = int(len(X) * 0.8)
        if split_idx >= len(X) - 1:
            split_idx = len(X) - 5 # Резерв, если данных мало
            
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        self.X_test = X_test
        self.y_test = y_test

        self.model.fit(X_train, y_train)
        self.is_fitted = True

    def evaluate(self) -> Dict[str, Any]:
        if not self.is_fitted:
            raise ValueError("Модель не обучена!")

        y_pred = self.model.predict(self.X_test)
        y_true = self.y_test.values

        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mape = mean_absolute_percentage_error(y_true, y_pred) * 100

        return {
            "model_name": "RandomForest",
            "rmse": rmse,
            "mape": mape,
            "y_pred": y_pred,
            "y_true": y_true,
        }

    def forecast(self, last_values: np.ndarray, steps: int = 30) -> np.ndarray:
        """
        Рекурсивный прогноз на `steps` шагов вперёд.
        last_values: последние n_lags значений ряда.
        """
        if not self.is_fitted:
             raise ValueError("Модель не обучена!")
             
        if len(last_values) < self.n_lags:
            raise ValueError(
                f"Недостаточно данных для прогноза. Требуется {self.n_lags}, передано {len(last_values)}"
            )
            
        # Берем только последние n_lags значений, если передали больше
        current_input = last_values[-self.n_lags:].copy()
        predictions = []

        for _ in range(steps):
            # RF ожидает (n_samples, n_features)
            # Признаки должны идти в том же порядке: lag_1 (последнее), lag_2 (предпоследнее)...
            # Но в _create_lag_features: lag_1 = shift(1).
            # Если current_input = [t-10, ..., t-2, t-1], то 
            # lag_1 = t-1, lag_2 = t-2 ...
            # Значит нам нужно перевернуть current_input, чтобы получить [lag_1, lag_2, ...] ?
            # Проверим: в _create_lag_features колонки lag_1...lag_N.
            # Если у нас ряд [10, 20, 30], lag=1.
            # Строка для 30: target=30, lag_1=20.
            # Значит lag_1 - это предыдущее значение.
            # current_input (в хронологическом порядке) = [..., t-2, t-1].
            # Нам нужно подать признаки: lag_1 (это t-1), lag_2 (это t-2).
            # То есть current_input нужно перевернуть.
            
            features = current_input[::-1].reshape(1, -1)
            
            pred = self.model.predict(features)[0]
            predictions.append(pred)
            
            # Сдвигаем окно
            current_input = np.roll(current_input, -1)
            current_input[-1] = pred

        return np.array(predictions)
