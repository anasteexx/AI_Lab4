from pathlib import Path
import json
from openai import OpenAI


MODEL = "gpt-4o-mini"
CHUNK_WORDS = 300

client = OpenAI()

project_folder = Path(__file__).resolve().parent
document_path = project_folder / "large_document.txt"
results_path = project_folder / "lab4_results.json"

if not document_path.exists():
    raise SystemExit(
        "Не знайдено large_document.txt. "
        "Створи цей файл поруч із main.py та додай до нього великий текст."
    )

document = document_path.read_text(encoding="utf-8").strip()

if not document:
    raise SystemExit("Файл large_document.txt порожній.")

word_count = len(document.split())

print(f"Модель: {MODEL}")
print(f"Документ: {document_path.name}")
print(f"Кількість слів у документі: {word_count}")

if word_count < 1000:
    print("Увага: для завдання 5 бажано використати текст від 1000 слів.")


def ask_model(title, messages, **parameters):
    """Виводить prompt, надсилає його моделі та показує відповідь."""
    print(f"\n{'=' * 70}")
    print(title)
    print("-" * 70)

    for message in messages:
        if message["role"] == "system":
            print(f"Системна роль:\n{message['content']}\n")
        else:
            print(f"Prompt:\n{message['content']}\n")

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            **parameters
        )
        answer = response.choices[0].message.content.strip()
    except Exception as error:
        print(f"Помилка API: {error}")
        raise SystemExit("Виконання зупинено через помилку API.")

    print(f"Відповідь:\n{answer}")
    return answer


def ask_user(title, prompt, **parameters):
    """Надсилає звичайний prompt від користувача."""
    return ask_model(
        title,
        [{"role": "user", "content": prompt}],
        **parameters
    )


results = {}


# ============================================================
# ЗАВДАННЯ 1. ЗВИЧАЙНИЙ І ПРОСУНУТИЙ PROMPT
# ============================================================

print("\n\nЗАВДАННЯ 1. ПРОСУНУТІ ТЕХНІКИ PROMPT ENGINEERING")

short_text = """
Штучний інтелект використовують в освіті для створення навчальних
матеріалів, пояснення складних тем і персоналізації навчання. Системи
можуть пропонувати вправи відповідно до рівня студента та швидко давати
зворотний зв’язок. Водночас відповіді ШІ можуть містити помилки, тому
важливу інформацію потрібно перевіряти. Під час роботи з такими системами
не слід передавати конфіденційні дані студентів.
"""

simple_prompt = (
    "Проаналізуй текст і визнач його основні ідеї:\n"
    f"{short_text}"
)

advanced_prompt = (
    "Ти — викладач університету, який готує пояснення для студентів "
    "першого курсу. Проаналізуй наведений текст поетапно:\n"
    "1. Визнач його основну тему.\n"
    "2. Виділи три ключові ідеї.\n"
    "3. Назви два основні поняття.\n"
    "4. Сформулюй короткий висновок.\n"
    "Використовуй лише інформацію з тексту. "
    "Подай результат чотирма окремими пунктами українською мовою "
    "та вкладися у 120 слів.\n\n"
    f"Текст:\n{short_text}"
)

simple_result = ask_user("Завдання 1 — звичайний prompt", simple_prompt)
advanced_result = ask_user("Завдання 1 — просунутий prompt", advanced_prompt)

task_1_comparison_prompt = (
    "Порівняй дві відповіді на той самий текст. "
    "Оціни точність, повноту, структуру та відповідність запиту. "
    "Коротко поясни, який prompt дав корисніший результат і чому.\n\n"
    f"Звичайний prompt — відповідь:\n{simple_result}\n\n"
    f"Просунутий prompt — відповідь:\n{advanced_result}"
)

task_1_comparison = ask_user(
    "Завдання 1 — порівняння результатів",
    task_1_comparison_prompt
)

results["Завдання 1"] = {
    "звичайний_prompt": simple_prompt,
    "відповідь_на_звичайний": simple_result,
    "просунутий_prompt": advanced_prompt,
    "відповідь_на_просунутий": advanced_result,
    "порівняння": task_1_comparison
}


# ============================================================
# ЗАВДАННЯ 2. ДЕКОМПОЗИЦІЯ СКЛАДНОЇ ЗАДАЧІ
# ============================================================

print("\n\nЗАВДАННЯ 2. ДЕКОМПОЗИЦІЯ СКЛАДНОЇ ЗАДАЧІ")

one_step_prompt = (
    "На основі тексту створи п’ять тестових запитань. "
    "Для кожного запитання наведи чотири варіанти відповіді "
    "(А, Б, В, Г), познач правильний варіант і коротко поясни його.\n\n"
    f"Текст:\n{short_text}"
)

one_step_result = ask_user(
    "Завдання 2 — один загальний prompt",
    one_step_prompt
)

facts_prompt = (
    "Прочитай текст і виділи п’ять ключових понять або фактів, "
    "які можна використати для створення тестових запитань. "
    "Відповідь подай нумерованим списком.\n\n"
    f"Текст:\n{short_text}"
)

facts_result = ask_user(
    "Завдання 2 — етап 1: виділення понять і фактів",
    facts_prompt
)

questions_prompt = (
    "На основі тексту та списку ключових понять створи п’ять "
    "тестових запитань. Для кожного наведи чотири варіанти відповіді "
    "(А, Б, В, Г). Поки що не позначай правильні відповіді.\n\n"
    f"Текст:\n{short_text}\n\n"
    f"Поняття і факти:\n{facts_result}"
)

questions_result = ask_user(
    "Завдання 2 — етап 2: створення тестових запитань",
    questions_prompt
)

answer_key_prompt = (
    "Перевір ці тестові запитання за початковим текстом. "
    "Для кожного вкажи правильну літеру та коротке пояснення. "
    "Якщо запитання або варіанти відповіді не відповідають тексту, "
    "зазнач це.\n\n"
    f"Початковий текст:\n{short_text}\n\n"
    f"Тестові запитання:\n{questions_result}"
)

answer_key_result = ask_user(
    "Завдання 2 — етап 3: перевірка та ключ відповідей",
    answer_key_prompt
)

decomposed_result = (
    "Тестові запитання:\n"
    f"{questions_result}\n\n"
    "Ключ відповідей:\n"
    f"{answer_key_result}"
)

task_2_comparison_prompt = (
    "Порівняй результати створення тесту одним загальним prompt "
    "і послідовністю з трьох етапів. Оціни точність, повноту, "
    "структуру та можливі помилки. Зроби короткий висновок, "
    "чи допомогла декомпозиція.\n\n"
    f"Результат одного prompt:\n{one_step_result}\n\n"
    f"Результат декомпозиції:\n{decomposed_result}"
)

task_2_comparison = ask_user(
    "Завдання 2 — порівняння підходів",
    task_2_comparison_prompt
)

results["Завдання 2"] = {
    "один_prompt": one_step_result,
    "поняття_та_факти": facts_result,
    "тестові_запитання": questions_result,
    "ключ_відповідей": answer_key_result,
    "результат_декомпозиції": decomposed_result,
    "порівняння": task_2_comparison
}


# ============================================================
# ЗАВДАННЯ 3. ІМІТАЦІЯ REACT
# ============================================================

print("\n\nЗАВДАННЯ 3. ІМІТАЦІЯ REACT")

react_text = (
    "У тексті зазначено, що навчальний застосунок пропонує студентам "
    "персоналізовані вправи. Автор також стверджує, що персоналізація "
    "може підвищити зацікавленість у навчанні. У самому тексті не наведено "
    "результатів дослідження, які підтверджували б це твердження."
)

react_prompt = (
    "Проаналізуй текст і відокрем твердження, прямо наведені в тексті, "
    "від висновків або припущень автора.\n\n"
    "Виконай роботу в такій структурі:\n"
    "1. План: коротко назви три кроки аналізу.\n"
    "2. Виконання: подай таблицю з твердженням і його типом "
    "(інформація з тексту або висновок автора).\n"
    "3. Перевірка: звір кожну класифікацію з наведеним текстом.\n"
    "4. Результат: сформулюй короткий підсумок.\n"
    "Не додавай фактів, яких немає в тексті. "
    "Показуй короткий план і перевірку, а не приховані міркування.\n\n"
    f"Текст:\n{react_text}"
)

react_result = ask_user("Завдання 3 — ReAct prompt", react_prompt)

results["Завдання 3"] = {
    "prompt": react_prompt,
    "результат": react_result
}


# ============================================================
# ЗАВДАННЯ 4. СТРУКТУРОВАНИЙ РЕЗУЛЬТАТ У JSON
# ============================================================

print("\n\nЗАВДАННЯ 4. ФОРМУВАННЯ JSON")

json_prompt = (
    "Проаналізуй короткий текст про використання ШІ в освіті "
    "та поверни результат як JSON-об’єкт із такими полями:\n"
    "- topic: рядок з темою;\n"
    "- key_ideas: масив із трьох ключових ідей;\n"
    "- keywords: масив із трьох ключових понять;\n"
    "- conclusion: короткий висновок.\n"
    "Поверни лише коректний JSON без Markdown і пояснень.\n\n"
    f"Текст:\n{short_text}"
)

json_result = ask_user(
    "Завдання 4 — запит структурованої відповіді",
    json_prompt,
    response_format={"type": "json_object"}
)

try:
    parsed_json = json.loads(json_result)
    required_fields = {"topic", "key_ideas", "keywords", "conclusion"}

    if required_fields.issubset(parsed_json.keys()):
        print("\nJSON коректний: усі потрібні поля присутні.")
    else:
        missing_fields = required_fields - set(parsed_json.keys())
        print(f"\nJSON розібрано, але бракує полів: {missing_fields}")

    print("Розібраний JSON:")
    print(json.dumps(parsed_json, ensure_ascii=False, indent=2))

except json.JSONDecodeError as error:
    parsed_json = None
    print(f"\nНе вдалося розібрати JSON: {error}")

results["Завдання 4"] = {
    "prompt": json_prompt,
    "результат_json": json_result,
    "розібрані_дані": parsed_json
}


# ============================================================
# ЗАВДАННЯ 5. ВЕЛИКИЙ КОНТЕКСТ І CHUNKING
# ============================================================

print("\n\nЗАВДАННЯ 5. РОБОТА З ВЕЛИКИМ КОНТЕКСТОМ")

full_text_prompt = (
    "Узагальни документ українською мовою. "
    "Збережи його головну тему, ключові ідеї та важливі обмеження. "
    "Не додавай інформації, якої немає в документі. "
    "Оформи результат 5–8 пунктами.\n\n"
    f"Документ:\n{document}"
)

full_text_summary = ask_user(
    "Завдання 5.1 — узагальнення всього тексту одним запитом",
    full_text_prompt
)

words = document.split()
chunks = [
    " ".join(words[index:index + CHUNK_WORDS])
    for index in range(0, len(words), CHUNK_WORDS)
]

print(f"\nДокумент поділено на {len(chunks)} фрагментів "
      f"по максимум {CHUNK_WORDS} слів.")

chunk_summaries = []

for number, chunk in enumerate(chunks, start=1):
    chunk_prompt = (
        "Стисло узагальни цей фрагмент у 2–3 реченнях. "
        "Збережи важливі факти й не додавай відомостей ззовні.\n\n"
        f"Фрагмент:\n{chunk}"
    )

    summary = ask_user(
        f"Завдання 5.2 — узагальнення фрагмента {number}",
        chunk_prompt
    )
    chunk_summaries.append(summary)

combined_summaries = "\n\n".join(
    f"Узагальнення фрагмента {number}:\n{summary}"
    for number, summary in enumerate(chunk_summaries, start=1)
)

final_chunk_prompt = (
    "На основі узагальнень усіх фрагментів створи цілісне узагальнення "
    "початкового документа українською мовою. "
    "Прибери повтори, збережи головні ідеї та важливі обмеження. "
    "Подай результат 5–8 пунктами.\n\n"
    f"Узагальнення фрагментів:\n{combined_summaries}"
)

chunked_summary = ask_user(
    "Завдання 5.2 — загальне узагальнення після chunking",
    final_chunk_prompt
)

chunk_comparison_prompt = (
    "Порівняй два узагальнення того самого документа: отримане одним "
    "запитом і отримане через chunking. Оціни повноту, точність, "
    "збереження важливої інформації, структурованість і можливі пропуски. "
    "Наприкінці зроби короткий висновок про доцільність chunking.\n\n"
    f"Узагальнення без chunking:\n{full_text_summary}\n\n"
    f"Узагальнення після chunking:\n{chunked_summary}"
)

chunk_comparison = ask_user(
    "Завдання 5.3 — порівняння результатів",
    chunk_comparison_prompt
)

results["Завдання 5"] = {
    "файл": document_path.name,
    "кількість_слів": word_count,
    "кількість_chunks": len(chunks),
    "розмір_chunk_у_словах": CHUNK_WORDS,
    "без_chunking": full_text_summary,
    "узагальнення_chunks": chunk_summaries,
    "після_chunking": chunked_summary,
    "порівняння": chunk_comparison
}


# ============================================================
# ЗАВДАННЯ 6. TEMPERATURE ТА TOP-P
# ============================================================

print("\n\nЗАВДАННЯ 6. ДОСЛІДЖЕННЯ ПАРАМЕТРІВ ГЕНЕРАЦІЇ")

generation_prompt = (
    "Запропонуй три практичні ідеї, як студент може використати "
    "штучний інтелект для підготовки до іспиту. "
    "Для кожної ідеї додай коротке пояснення."
)

temperature_results = {}

for temperature in [0, 0.5, 1]:
    answer = ask_user(
        f"Завдання 6 — temperature = {temperature}",
        generation_prompt,
        temperature=temperature
    )
    temperature_results[str(temperature)] = answer

top_p_results = {}

for top_p in [0.5, 0.8, 1.0]:
    answer = ask_user(
        f"Завдання 6 — top_p = {top_p}",
        generation_prompt,
        top_p=top_p
    )
    top_p_results[str(top_p)] = answer

results["Завдання 6"] = {
    "спільний_prompt": generation_prompt,
    "temperature": temperature_results,
    "top_p": top_p_results
}


# ============================================================
# ЗАВДАННЯ 7. ПІДСУМКОВА ПОРІВНЯЛЬНА ТАБЛИЦЯ
# ============================================================

print("\n\nЗАВДАННЯ 7. ЗАГАЛЬНЕ ПОРІВНЯННЯ")

evaluation_data = {
    "звичайний_prompt": simple_result,
    "просунутий_prompt": advanced_result,
    "декомпозиція": decomposed_result,
    "chunking": chunked_summary,
    "без_chunking": full_text_summary,
    "temperature": temperature_results,
    "top_p": top_p_results
}

table_prompt = (
    "На основі наведених реальних результатів підготуй чернетку "
    "підсумкової таблиці українською мовою.\n"
    "Колонки таблиці: Підхід, Якість, Повнота, Стабільність, Креативність. "
    "Оціни кожен критерій від 1 до 5 та коротко обґрунтуй оцінки.\n"
    "Додай рядки: Простий prompt, Просунутий prompt, Декомпозиція, "
    "Chunking, Temperature = 0, Temperature = 0.5, Temperature = 1, "
    "top_p = 0.5, top_p = 0.8, top_p = 1.0.\n"
    "Не стверджуй, що одна відповідь доводить загальну стабільність моделі: "
    "для кожного параметра виконано лише один запуск. "
    "Після таблиці напиши висновки про те, коли корисні декомпозиція "
    "і chunking, та які параметри краще підходять для точних або творчих задач.\n\n"
    f"Результати:\n{json.dumps(evaluation_data, ensure_ascii=False, indent=2)}"
)

final_comparison = ask_user(
    "Завдання 7 — підсумкова таблиця та висновки",
    table_prompt
)

results["Завдання 7"] = {
    "підсумкова_таблиця_та_висновки": final_comparison
}


# ============================================================
# ЗБЕРЕЖЕННЯ РЕЗУЛЬТАТІВ
# ============================================================

results_path.write_text(
    json.dumps(results, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print(f"\n\nУсі результати збережено у файлі: {results_path.name}")
print("Перевір згенеровані порівняння й оцінки перед перенесенням у звіт.")