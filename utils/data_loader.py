import yfinance as yf
import pandas as pd
from functools import lru_cache
import asyncio
from concurrent.futures import ThreadPoolExecutor

# Глобальный пул потоков для запросов, чтобы не блокировать event loop
_executor = ThreadPoolExecutor(max_workers=4)

@lru_cache(maxsize=128)
def _fetch_stock_data_sync(ticker: str, period_days: int = 730) -> pd.DataFrame:
    """
    Синхронная версия загрузки данных с кэшированием.
    """
    try:
        # Загружаем данные
        # progress=False отключает бар загрузки
        hist = yf.download(
            ticker, period=f"{period_days}d", auto_adjust=True, progress=False, timeout=10
        )

        if hist is None or hist.empty:
            raise ValueError(f"Тикер '{ticker}' не найден или данные недоступны.")

        # Обработка мультииндекса
        if isinstance(hist.columns, pd.MultiIndex):
            try:
                close_series = hist["Close"].iloc[:, 0]
            except Exception:
                close_series = hist.iloc[:, 0]
        elif "Close" in hist.columns:
            close_series = hist["Close"]
        else:
            close_series = hist.iloc[:, 0]

        df = close_series.to_frame(name="Close")
        df.index.name = "Date"
        
        df.dropna(inplace=True)
        
        if len(df) < 10:
             raise ValueError(f"Недостаточно данных для анализа {ticker} (всего {len(df)} дн).")
             
        return df

    except Exception as e:
        error_str = str(e).lower()
        if "timeout" in error_str or "connection" in error_str:
            raise RuntimeError("Ошибка соединения с сервером данных. Попробуйте позже.")
        elif "not found" in error_str or "empty" in error_str:
            raise ValueError(f"Акция '{ticker}' не найдена. Проверьте правильность написания.")
        raise e

async def fetch_stock_data(ticker: str, period_days: int = 730) -> pd.DataFrame:
    """
    Асинхронная обертка для загрузки данных.
    Запускает синхронную функцию в отдельном потоке.
    """
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        None, _fetch_stock_data_sync, ticker, period_days
    )
