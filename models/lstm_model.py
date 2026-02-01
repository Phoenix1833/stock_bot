import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from typing import Tuple, Dict, Any

class LSTMModel:
    def __init__(self, n_lags: int = 30, epochs: int = 50, batch_size: int = 32):
        self.n_lags = n_lags
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None
        self.scaler = MinMaxScaler()
        self.is_fitted = False
        
        # Данные для оценки
        self.X_test_raw = None
        self.y_test_raw = None

    def _create_sequences(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Создаёт последовательности: X — окно из n_lags, y — следующее значение."""
        X, y = [], []
        if len(data) <= self.n_lags:
            raise ValueError(f"Недостаточно данных ({len(data)}) для создания окна размером {self.n_lags}")
            
        for i in range(self.n_lags, len(data)):
            X.append(data[i - self.n_lags : i])
            y.append(data[i])
        return np.array(X), np.array(y)

    def fit(self, series: pd.Series) -> None:
        # Нормализация
        values = series.values.reshape(-1, 1)
        scaled_values = self.scaler.fit_transform(values).flatten()

        # Разделение на train/test (80/20)
        split_idx = int(len(scaled_values) * 0.8)
        # Убедимся, что train достаточно длинный
        if split_idx <= self.n_lags:
             # Если данных мало, берем хотя бы n_lags + 1 для train
             split_idx = len(scaled_values) - 10 
        
        train_data = scaled_values[:split_idx]
        test_data = scaled_values[split_idx:]
        
        # Важно: для тестовой выборки нам нужны данные из "прошлого" (конца train), 
        # чтобы предсказать первую точку test.
        # Поэтому добавим хвост train к test
        test_input = np.concatenate((train_data[-self.n_lags:], test_data))

        # Создание последовательностей
        X_train, y_train = self._create_sequences(train_data)
        X_test, y_test = self._create_sequences(test_input)

        self.X_test_raw = X_test
        self.y_test_raw = y_test

        # Изменение формы для LSTM: [samples, timesteps, features]
        X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
        
        # Построение модели
        self.model = Sequential([
            Input(shape=(self.n_lags, 1)),
            LSTM(50, return_sequences=True),
            Dropout(0.2),
            LSTM(50, return_sequences=False),
            Dropout(0.2),
            Dense(25),
            Dense(1)
        ])

        self.model.compile(optimizer=Adam(learning_rate=0.001), loss="mse")

        # Early Stopping для предотвращения переобучения
        es = EarlyStopping(monitor='loss', patience=5, restore_best_weights=True)

        self.model.fit(
            X_train, 
            y_train, 
            batch_size=self.batch_size, 
            epochs=self.epochs, 
            verbose=0,
            callbacks=[es]
        )

        self.is_fitted = True

    def evaluate(self) -> Dict[str, Any]:
        if not self.is_fitted:
            raise ValueError("Модель не обучена!")

        X_test = self.X_test_raw.reshape((self.X_test_raw.shape[0], self.n_lags, 1))
        y_pred_scaled = self.model.predict(X_test, verbose=0).flatten()
        y_true_scaled = self.y_test_raw

        # Обратное масштабирование
        y_pred = self.scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
        y_true = self.scaler.inverse_transform(y_true_scaled.reshape(-1, 1)).flatten()

        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mape = mean_absolute_percentage_error(y_true, y_pred) * 100

        return {
            "model_name": "LSTM",
            "rmse": rmse,
            "mape": mape,
            "y_pred": y_pred,
            "y_true": y_true,
        }

    def forecast(self, last_window: np.ndarray, steps: int = 30) -> np.ndarray:
        if not self.is_fitted:
            raise ValueError("Модель не обучена!")

        # Нормализуем входное окно
        last_window_scaled = self.scaler.transform(last_window.reshape(-1, 1)).flatten()
        current_input = last_window_scaled.copy()
        predictions_scaled = []

        for _ in range(steps):
            x = current_input[-self.n_lags:].reshape((1, self.n_lags, 1))
            pred_scaled = self.model.predict(x, verbose=0)[0, 0]
            predictions_scaled.append(pred_scaled)
            current_input = np.append(current_input, pred_scaled)

        # Обратное масштабирование результата
        predictions_scaled = np.array(predictions_scaled).reshape(-1, 1)
        predictions = self.scaler.inverse_transform(predictions_scaled).flatten()
        
        return predictions
