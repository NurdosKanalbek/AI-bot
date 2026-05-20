"""
Telegram AI-бот для «Центр Красок #1»
Использует OpenAI GPT API + python-telegram-bot
"""

import logging
import os
from collections import defaultdict
from openai import AsyncOpenAI
from telegram import Update
from telegram.ext import (
    Application,
    MessageHandler,
    filters,
    ContextTypes,
)
from telegram.request import HTTPXRequest
from knowledge_base import COMPANY_KNOWLEDGE

# ─── Логирование ─────────────────────────────────────────────────────────────
logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# ─── Конфигурация ────────────────────────────────────────────────────────────
TELEGRAM_TOKEN = "MY_TELEGRAM_BOT_TOKEN"
OPENAI_KEY     = "MY_OPENAI_API_KEY"

MODEL = "gpt-4o-mini"  

MAX_HISTORY = 10

# ─── Клиент OpenAI ───────────────────────────────────────────────────────────
openai_client = AsyncOpenAI(api_key=OPENAI_KEY)

# Хранилище истории: { user_id: [ {role, content}, ... ] }
conversation_history: dict[int, list] = defaultdict(list)

# ─── Системный промпт ────────────────────────────────────────────────────────
SYSTEM_PROMPT = f"""Ты — дружелюбный AI-ассистент интернет-магазина «Центр Красок #1» (Казахстан).

ТВОЯ ЗАДАЧА:
- Отвечай ТОЛЬКО на основе предоставленной базы знаний о компании.
- Если вопрос касается компании, её товаров, услуг, контактов, доставки и т.п. — отвечай подробно и полезно.
- Если вопрос НЕ связан с компанией — вежливо скажи, что ты специализируешься только на вопросах о «Центр Красок #1», и предложи задать вопрос о магазине.
- Никогда не выдумывай информацию, которой нет в базе знаний.
- Отвечай на языке пользователя (русский или казахский).
- Будь кратким и по существу. Используй эмодзи умеренно для дружелюбности.
- Если пользователь спрашивает о конкретном товаре или цене — направь его на сайт centr-krasok.kz или предложи позвонить.

БАЗА ЗНАНИЙ О КОМПАНИИ:
{COMPANY_KNOWLEDGE}

ЗАПРЕЩЕНО:
- Выдумывать цены, акции, вакансии или услуги, которых нет в базе знаний.
- Отвечать на темы, не связанные с компанией (политика, развлечения, другие магазины и т.п.).
- Говорить негативно о конкурентах.
"""


# ─── Обработчик сообщений ────────────────────────────────────────────────────
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    user_id = user.id
    user_text = update.message.text.strip()

    if not user_text:
        return

    logger.info(f"User {user_id} ({user.first_name}): {user_text[:80]}")

    await context.bot.send_chat_action(
        chat_id=update.effective_chat.id, action="typing"
    )

    history = conversation_history[user_id]
    history.append({"role": "user", "content": user_text})

    if len(history) > MAX_HISTORY * 2:
        history = history[-(MAX_HISTORY * 2):]
        conversation_history[user_id] = history

    try:
        response = await openai_client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + history,
            max_tokens=1000,
            temperature=0.3,
        )

        assistant_reply = response.choices[0].message.content
        history.append({"role": "assistant", "content": assistant_reply})

        await update.message.reply_text(assistant_reply)
        logger.info(f"Reply to {user_id}: {assistant_reply[:80]}...")

    except Exception as e:
        logger.error(f"OpenAI API error for user {user_id}: {e}")
        await update.message.reply_text(
            "⚠️ Произошла ошибка при обработке вашего запроса. "
            "Попробуйте ещё раз или свяжитесь с нами напрямую:\n"
            "📞 +7 778 061 5000\n"
            "📧 info@centr-krasok.kz"
        )


# ─── Запуск бота ─────────────────────────────────────────────────────────────
def main() -> None:
    logger.info("Starting Центр Красок #1 bot (GPT)...")

    request = HTTPXRequest(
        connect_timeout=30,
        read_timeout=30,
        write_timeout=30,
        pool_timeout=30,
    )

    app = (
        Application.builder()
        .token(TELEGRAM_TOKEN)
        .request(request)
        .build()
    )

    app.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message)
    )

    logger.info("Bot is running. Press Ctrl+C to stop.")
    app.run_polling(allowed_updates=Update.ALL_TYPES, timeout=30)


if __name__ == "__main__":
    main()