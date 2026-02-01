import asyncio
import io
from typing import Dict, Any, Tuple
import pandas as pd
from aiogram.types import BufferedInputFile

from config import Config
from utils.data_loader import fetch_stock_data
from models.model_selector import ModelSelector
from utils.strategy import calculate_profit, generate_forecast_dates
from utils.visualizer import plot_forecast
from utils.logger import log_request

class ForecastService:
    @staticmethod
    async def process_request(ticker: str, amount: float, user_id: int) -> Dict[str, Any]:
        """
        Полный цикл обработки запроса: от загрузки данных до формирования ответа.
        Возвращает словарь с результатами для отправки пользователю.
        """
        # 1. Загрузка данных (уже асинхронная)
        df = await fetch_stock_data(ticker, period_days=Config.HISTORY_DAYS)
        current_price = df["Close"].iloc[-1]
        last_date = df.index[-1]

        # 2. Обучение моделей и выбор лучшей (тяжелая операция -> в поток)
        # Оборачиваем синхронный код в функцию
        def _run_models(series: pd.Series):
            selector = ModelSelector(forecast_days=Config.FORECAST_DAYS)
            return selector.select_best(series)

        loop = asyncio.get_running_loop()
        best_model, model_name, metrics, forecast = await loop.run_in_executor(
            None, _run_models, df["Close"]
        )

        # 3. Расчет стратегии и дат
        forecast_dates = generate_forecast_dates(last_date, Config.FORECAST_DAYS)
        
        strategy_result = calculate_profit(
            investment=amount,
            forecast=forecast,
            dates=forecast_dates,
            current_price=current_price,
        )

        # 4. Построение графика (IO/CPU операция -> в поток)
        def _create_plot():
            return plot_forecast(
                df["Close"], 
                forecast, 
                ticker, 
                days_history=Config.PLOT_HISTORY_DAYS, 
                forecast_days=Config.FORECAST_DAYS
            )
            
        buf = await loop.run_in_executor(None, _create_plot)
        photo_file = BufferedInputFile(
            buf.getvalue(), filename=f"{ticker}_forecast.png"
        )

        # 5. Подготовка статистики для ответа
        price_change_pct = ((forecast[-1] - current_price) / current_price) * 100
        
        # Логирование (можно асинхронно, но здесь просто вызов функции)
        # В идеале логгер тоже должен быть неблокирующим, но стандартный logging потокобезопасен
        from datetime import datetime
        log_request(
            user_id=user_id,
            timestamp=datetime.now(),
            ticker=ticker,
            investment=amount,
            best_model=model_name,
            metric_name="MAPE",
            metric_value=metrics["mape"],
            profit=strategy_result["profit"],
        )

        return {
            "ticker": ticker,
            "current_price": current_price,
            "forecast_price": forecast[-1],
            "price_change_pct": price_change_pct,
            "photo": photo_file,
            "strategy": strategy_result,
            "model_name": model_name,
            "mape": metrics["mape"]
        }
