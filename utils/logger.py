import csv
import os
from datetime import datetime

LOG_FILE = "logs.csv"


def log_request(
    user_id: int,
    timestamp: datetime,
    ticker: str,
    investment: float,
    best_model: str,
    metric_name: str,
    metric_value: float,
    profit: float,
):
    """Записывает запрос в CSV-файл."""
    file_exists = os.path.isfile(LOG_FILE)

    with open(LOG_FILE, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(
                [
                    "user_id",
                    "timestamp",
                    "ticker",
                    "investment",
                    "best_model",
                    "metric_name",
                    "metric_value",
                    "profit",
                ]
            )
        writer.writerow(
            [
                user_id,
                timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                ticker,
                round(investment, 2),
                best_model,
                metric_name,
                round(metric_value, 4),
                round(profit, 2),
            ]
        )
