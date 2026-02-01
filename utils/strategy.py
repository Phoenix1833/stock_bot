import numpy as np
from scipy.signal import argrelextrema
from typing import List, Tuple, Optional
from datetime import timedelta


def find_trading_signals(forecast: np.ndarray, dates: List[str]) -> dict:
    """
    Находит сигналы покупки и продажи в прогнозе.
    Возвращает словарь с датами и ценами.
    """
    if len(forecast) < 3:
        return {"buy_signals": [], "sell_signals": []}

    # Преобразуем в массив
    prices = np.array(forecast)

    # Находим локальные минимумы и максимумы (окно = 1)
    buy_idx = argrelextrema(prices, np.less, order=1)[0]
    sell_idx = argrelextrema(prices, np.greater, order=1)[0]

    # Формируем списки
    buy_signals = [
        {"day": int(i), "date": dates[i], "price": float(prices[i])} for i in buy_idx
    ]
    sell_signals = [
        {"day": int(i), "date": dates[i], "price": float(prices[i])} for i in sell_idx
    ]

    return {"buy_signals": buy_signals, "sell_signals": sell_signals}


def calculate_profit(
    investment: float, forecast: np.ndarray, dates: List[str], current_price: float
) -> dict:
    """
    Рассчитывает прибыль по простой стратегии:
    - Покупаем в первый локальный минимум;
    - Продаем в первый локальный максимум после него;
    - Повторяем, пока есть сигналы.
    """
    signals = find_trading_signals(forecast, dates)
    buy_signals = sorted(signals["buy_signals"], key=lambda x: x["day"])
    sell_signals = sorted(signals["sell_signals"], key=lambda x: x["day"])

    transactions = []
    cash = investment
    shares = 0.0
    i_buy = 0
    i_sell = 0

    # Простая стратегия: чередуем покупку и продажу
    while i_buy < len(buy_signals) and i_sell < len(sell_signals):
        buy = buy_signals[i_buy]
        # Находим первую продажу ПОСЛЕ покупки
        sell = None
        for j in range(i_sell, len(sell_signals)):
            if sell_signals[j]["day"] > buy["day"]:
                sell = sell_signals[j]
                i_sell = j + 1
                break
        if not sell:
            break

        # Покупка
        shares_to_buy = cash / buy["price"]
        shares += shares_to_buy
        cash = 0.0
        transactions.append(
            {
                "action": "ПОКУПКА",
                "date": buy["date"],
                "price": buy["price"],
                "shares": shares_to_buy,
            }
        )

        # Продажа
        cash = shares * sell["price"]
        shares = 0.0
        transactions.append(
            {
                "action": "ПРОДАЖА",
                "date": sell["date"],
                "price": sell["price"],
                "shares": shares_to_buy,
            }
        )

        i_buy += 1

    # Если остались акции — не учитываем (стратегия требует закрытых позиций)
    final_value = cash  # только наличные
    profit = final_value - investment
    profit_pct = (profit / investment) * 100 if investment > 0 else 0

    # Формируем рекомендацию
    if not transactions:
        recommendation = "Сигналы отсутствуют."
        profit = 0.0
        profit_pct = 0.0
    else:
        recommendation = "Рекомендуемая стратегия:"

    return {
        "recommendation": recommendation,
        "transactions": transactions,
        "final_value": round(final_value, 2),
        "profit": round(profit, 2),
        "profit_pct": round(profit_pct, 2),
        "signals": signals,
    }


# В конец strategy.py
def generate_forecast_dates(last_date, days: int = 30):
    return [
        (last_date + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(1, days + 1)
    ]
