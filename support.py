import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://polza.ai/api/v1",
    api_key=os.environ["POLZA_API_KEY"],
)

MODEL = "deepseek/deepseek-v4.1-flash"

# База знаний для черновиков ответов
KNOWLEDGE = {
    "возврат": "Возврат товара возможен в течение 14 дней с момента покупки. Нужен чек и оригинальная упаковка.",
    "доставка": "Доставка занимает 3-5 рабочих дней. Отслеживание — по номеру заказа в личном кабинете.",
    "оплата": "Оплата принимается картой, через СБП или наличными при получении.",
    "техническая проблема": "Если приложение не работает, попробуйте перезапустить его и проверить обновления.",
}

CATEGORIES = list(KNOWLEDGE.keys()) + ["другое"]


def classify(text: str) -> str:
    """Определяет тематику обращения."""
    prompt = f"""Определи тематику обращения клиента. Варианты: {', '.join(CATEGORIES)}.
Ответь ТОЛЬКО названием категории, без пояснений.

Обращение: {text}"""
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return resp.choices[0].message.content.strip().lower()


def draft_reply(text: str, category: str) -> str:
    """Генерирует черновик ответа на основе категории и базы знаний."""
    kb = KNOWLEDGE.get(category, "Информации по этой теме нет, требуется уточнение у специалиста.")
    prompt = f"""Ты оператор поддержки. Составь вежливый черновик ответа клиенту.
Используй только информацию из базы знаний.

Обращение: {text}
Категория: {category}
База знаний: {kb}

Черновик ответа:"""
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return resp.choices[0].message.content


def process(text: str) -> dict:
    """Полный цикл: классификация → черновик."""
    category = classify(text)
    draft = draft_reply(text, category)
    return {"category": category, "draft": draft}


if __name__ == "__main__":
    print("Support Assistant запущен. Введите обращение (exit для выхода):")
    while True:
        q = input("Клиент: ").strip()
        if q.lower() in ("exit", "quit"):
            break
        if not q:
            continue
        result = process(q)
        print(f"\nКатегория: {result['category']}")
        print(f"Черновик ответа:\n{result['draft']}\n")
        print("—" * 40)