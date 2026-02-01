import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from io import BytesIO


def plot_forecast(
    historical_series: pd.Series,
    forecast: np.ndarray,
    ticker: str,
    days_history: int = 90,
    forecast_days: int = 30,
) -> BytesIO:
    """
    Строит профессиональный финансовый график в темной теме.
    """
    # 1. Подготовка данных
    # Берем "хвост" истории
    hist_recent = historical_series.tail(days_history)
    hist_dates = hist_recent.index
    hist_values = hist_recent.values

    last_date = hist_dates[-1]
    last_price = hist_values[-1]

    # Генерируем даты прогноза
    future_dates = [last_date + timedelta(days=i) for i in range(1, forecast_days + 1)]

    # Для непрерывности линии добавляем последнюю историческую точку в начало прогноза
    plot_forecast_dates = [last_date] + future_dates
    plot_forecast_values = np.concatenate(([last_price], forecast))

    # 2. Настройка стиля (Dark Theme)
    plt.style.use("dark_background")
    
    # Создаем фигуру
    fig, ax = plt.subplots(figsize=(12, 7))
    
    # Цвет фона графика (чуть светлее черного для контраста)
    ax.set_facecolor('#1e1e1e')
    fig.patch.set_facecolor('#121212')

    # 3. Отрисовка линий
    # История: Белая линия с легкой прозрачностью
    ax.plot(
        hist_dates, 
        hist_values, 
        label="История", 
        color="#ffffff", 
        linewidth=1.5,
        alpha=0.8
    )

    # Прогноз: Яркий Cyan (неоновый голубой)
    ax.plot(
        plot_forecast_dates, 
        plot_forecast_values, 
        label="Прогноз AI", 
        color="#00e5ff", 
        linestyle="-",  # Сплошная линия выглядит увереннее
        linewidth=2,
        marker='o',     # Точки на прогнозе
        markersize=3,
        markerfacecolor='white',
        markeredgecolor='#00e5ff'
    )
    
    # Зона неопределенности (визуальный эффект) - просто заливка под графиком прогноза
    ax.fill_between(
        plot_forecast_dates, 
        plot_forecast_values, 
        min(hist_values.min(), forecast.min()) * 0.99, 
        color='#00e5ff', 
        alpha=0.1
    )

    # 4. Аннотации
    # Последняя цена истории
    ax.annotate(
        f"${last_price:.2f}",
        xy=(last_date, last_price),
        xytext=(-40, 10),
        textcoords="offset points",
        color="white",
        fontsize=9,
        arrowprops=dict(arrowstyle="-", color="gray", alpha=0.5)
    )

    # Финальная цена прогноза (Target)
    final_price = forecast[-1]
    price_change = ((final_price - last_price) / last_price) * 100
    color_change = "#00ff00" if price_change >= 0 else "#ff0055"  # Зеленый или Красный
    
    ax.annotate(
        f"${final_price:.2f}\n({price_change:+.1f}%)",
        xy=(plot_forecast_dates[-1], final_price),
        xytext=(15, 0),
        textcoords="offset points",
        color=color_change,
        fontsize=11,
        fontweight='bold',
        bbox=dict(boxstyle="round,pad=0.3", fc="#1e1e1e", ec=color_change, alpha=0.9),
        arrowprops=dict(arrowstyle="->", color=color_change)
    )

    # 5. Оформление осей и сетки
    ax.grid(True, linestyle="--", linewidth=0.5, color="#444444", alpha=0.5)
    
    ax.set_title(f"{ticker} — AI Forecast ({forecast_days} Days)", fontsize=16, color="white", pad=20)
    
    # Форматирование дат
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    plt.xticks(rotation=0, ha='center')
    
    # Убираем рамки сверху и справа
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#444444')
    ax.spines['bottom'].set_color('#444444')

    plt.tight_layout()

    # 6. Сохранение
    buf = BytesIO()
    plt.savefig(buf, format="png", dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    
    return buf
