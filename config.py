import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

class Config:
    BOT_TOKEN = os.getenv("BOT_TOKEN")
    if not BOT_TOKEN:
        raise ValueError("BOT_TOKEN не найден в .env файле")

    BASE_DIR = Path(__file__).resolve().parent
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    
    # Настройки моделей
    FORECAST_DAYS = 30
    HISTORY_DAYS = 730  # 2 года данных
    
    # Настройки визуализации
    PLOT_HISTORY_DAYS = 90
    
    # Настройки кэша
    CACHE_SIZE = 128
