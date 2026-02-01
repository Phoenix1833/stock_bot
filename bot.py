import logging
import asyncio
from aiogram import Bot, Dispatcher, Router, F
from aiogram.types import Message
from aiogram.filters import Command, StateFilter
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.fsm.storage.memory import MemoryStorage

from config import Config
from services.forecast_service import ForecastService

# Настройка логирования
logging.basicConfig(level=Config.LOG_LEVEL)

# Инициализация бота
bot = Bot(token=Config.BOT_TOKEN)
storage = MemoryStorage()
dp = Dispatcher(storage=storage)
router = Router()


# Машина состояний
class UserInput(StatesGroup):
    # waiting_for_ticker больше не нужен явно, принимаем тикер в дефолтном состоянии
    waiting_for_amount = State()


DISCLAIMER = "\n\n⚠️ <i>Обучающий проект. Не фин. рекомендация.</i>"


@router.message(Command("start"))
async def cmd_start(message: Message, state: FSMContext):
    # Сбрасываем любое предыдущее состояние
    await state.clear()
    await message.answer(
        "📈 <b>Прогноз акций</b>\n"
        "Отправьте мне тикер компании (например: <b>AAPL</b>, <b>TSLA</b>, <b>BTC-USD</b>), "
        "чтобы получить прогноз." + DISCLAIMER,
        parse_mode="HTML",
    )


# Обработчик тикера. Срабатывает, если состояние пустое (None) и пришло текстовое сообщение
@router.message(StateFilter(None), F.text)
async def process_ticker(message: Message, state: FSMContext):
    ticker = message.text.strip().upper()
    
    # Игнорируем команды (на всякий случай, хотя Command должен перехватить раньше)
    if ticker.startswith("/"):
        return

    # Валидация
    if not ticker.replace(".", "").replace("-", "").isalpha() or len(ticker) > 10:
        await message.answer("❌ Это не похоже на тикер. Введите, например, AAPL или MSFT:")
        return
    
    await state.update_data(ticker=ticker)
    await message.answer(f"Тикер: {ticker}\nСумма инвестиции (USD):")
    await state.set_state(UserInput.waiting_for_amount)


@router.message(UserInput.waiting_for_amount)
async def get_amount(message: Message, state: FSMContext):
    try:
        amount = float(message.text.strip())
        if amount <= 0: raise ValueError
    except ValueError:
        await message.answer("❌ Введите положительное число:")
        return

    data = await state.get_data()
    ticker = data.get("ticker")
    
    if not ticker:
        await message.answer("⚠️ Ошибка состояния. Введите тикер заново.")
        await state.clear()
        return

    await message.answer(f"⏳ Анализирую {ticker}...")

    try:
        result = await ForecastService.process_request(ticker, amount, message.from_user.id)
        
        await message.answer_photo(
            photo=result["photo"], 
            caption=f"📊 {ticker} (+{Config.FORECAST_DAYS} дн). Модель: {result['model_name']}"
        )

        emoji = "📈" if result["price_change_pct"] >= 0 else "📉"
        report = (
            f"{emoji} <b>Прогноз:</b>\n"
            f"Цена: ${result['current_price']:.2f} → ${result['forecast_price']:.2f} ({result['price_change_pct']:+.2f}%)\n"
            f"MAPE: {result['mape']:.2f}%\n\n"
        )

        strategy = result["strategy"]
        report += f"💡 {strategy['recommendation']}\n"
        
        if strategy["transactions"]:
            for t in strategy["transactions"]:
                action = "🟢 Купить" if t["action"] == "ПОКУПКА" else "🔴 Продать"
                report += f"{action} {t['date']} (${t['price']:.2f})\n"
            report += f"\n💰 Прибыль: ${strategy['profit']:.2f} ({strategy['profit_pct']:+.2f}%)"
        else:
            report += "💰 Прибыль: $0.00"

        await message.answer(report, parse_mode="HTML")

    except ValueError as e:
        # Ошибки валидации данных или тикера
        await message.answer(f"⚠️ {str(e)}")
    except RuntimeError as e:
        # Ошибки соединения или таймаута
        await message.answer(f"🌐 {str(e)}")
    except Exception as e:
        # Непредвиденные ошибки
        logging.error(f"Error: {e}", exc_info=True)
        await message.answer("❌ Произошла ошибка при анализе. Попробуйте другой тикер или позже.")

    await message.answer("Введите следующий тикер:" + DISCLAIMER, parse_mode="HTML")
    await state.clear()


async def main():
    dp.include_router(router)
    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Бот остановлен")

async def main():
    dp.include_router(router)
    await bot.delete_webhook(drop_pending_updates=True)
    await dp.start_polling(bot)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Бот остановлен")
