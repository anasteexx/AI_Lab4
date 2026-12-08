from pathlib import Path
import json

import pandas as pd
import streamlit as st
from openai import OpenAI


# ------------------------------------------------------------
# Налаштування програми
# ------------------------------------------------------------

st.set_page_config(
    page_title="Лабораторна робота №4",
    page_icon="🧠",
    layout="wide"
)

MODEL = "gpt-4o-mini"
PROJECT_DIR = Path(__file__).resolve().parent
DOCUMENT_PATH = PROJECT_DIR / "large_document.txt"
RESULTS_PATH = PROJECT_DIR / "lab4_results.json"

SHORT_TEXT = """
Штучний інтелект використовують в освіті для створення навчальних
матеріалів, пояснення складних тем і персоналізації навчання. Системи
можуть пропонувати вправи відповідно до рівня студента та швидко давати
зворотний зв’язок. Водночас відповіді ШІ можуть містити помилки, тому
важливу інформацію потрібно перевіряти. Під час роботи з такими системами
не слід передавати конфіденційні дані студентів.
"""

st.title("Лабораторна робота №4")
st.subheader("Просунутий Prompt Engineering, Context Engineering та керування генерацією")
st.caption(f"Модель: {MODEL}")


# ------------------------------------------------------------
# Завантаження та збереження результатів
# ------------------------------------------------------------

def load_results():
    if RESULTS_PATH.exists():
        try:
            return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


if "results" not in st.session_state:
    st.session_state.results = load_results()


def save_result(task_name, result_name, value):
    st.session_state.results.setdefault(task_name, {})
    st.session_state.results[task_name][result_name] = value
    RESULTS_PATH.write_text(
        json.dumps(st.session_state.results, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )


# ------------------------------------------------------------
# Функція запиту до OpenAI API
# ------------------------------------------------------------

def ask_model(title, prompt, system_prompt=None, **parameters):
    messages = []

    if system_prompt:
        messages.append({
            "role": "system",
            "content": system_prompt
        })

    messages.append({
        "role": "user",
        "content": prompt
    })

    with st.expander(f"Prompt: {title}"):
        for message in messages:
            if message["role"] == "system":
                st.markdown("**Системна роль:**")
            else:
                st.markdown("**Запит користувача:**")
            st.code(message["content"])

    try:
        with st.spinner("Очікую відповідь моделі..."):
            client = OpenAI()
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                **parameters
            )

        answer = response.choices[0].message.content.strip()

        st.markdown("**Відповідь моделі:**")
        st.markdown(answer)

        return answer

    except Exception as error:
        st.error(f"Помилка під час запиту: {error}")
        return None


# ------------------------------------------------------------
# Вкладки для семи завдань
# ------------------------------------------------------------

tabs = st.tabs([
    "1. Prompt Engineering",
    "2. Декомпозиція",
    "3. ReAct",
    "4. JSON",
    "5. Chunking",
    "6. Параметри",
    "7. Порівняння"
])


# ============================================================
# ЗАВДАННЯ 1. ЗВИЧАЙНИЙ І ПРОСУНУТИЙ PROMPT
# ============================================================

with tabs[0]:
    st.header("Завдання 1. Просунуті техніки Prompt Engineering")
    st.write("Порівняння простого запиту та запиту з роллю, контекстом і кроками.")

    text_for_analysis = st.text_area(
        "Текст для аналізу",
        value=SHORT_TEXT,
        height=180,
        key="task1_text"
    )

    simple_prompt = (
        "Проаналізуй текст і визнач його основні ідеї:\n\n"
        f"{text_for_analysis}"
    )

    advanced_prompt = (
        "Ти — викладач університету, який готує пояснення для студентів "
        "першого курсу. Проаналізуй наведений текст поетапно:\n"
        "1. Визнач основну тему.\n"
        "2. Виділи три ключові ідеї.\n"
        "3. Назви два основні поняття.\n"
        "4. Сформулюй короткий висновок.\n"
        "Використовуй лише інформацію з тексту. Подай відповідь "
        "чотирма окремими пунктами українською мовою, до 120 слів.\n\n"
        f"Текст:\n{text_for_analysis}"
    )

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Виконати простий prompt", key="task1_simple_button"):
            answer = ask_model("Звичайний prompt", simple_prompt)
            if answer:
                save_result("Завдання 1", "звичайний_prompt", simple_prompt)
                save_result("Завдання 1", "відповідь_на_звичайний", answer)

    with col2:
        if st.button("Виконати просунутий prompt", key="task1_advanced_button"):
            answer = ask_model("Просунутий prompt", advanced_prompt)
            if answer:
                save_result("Завдання 1", "просунутий_prompt", advanced_prompt)
                save_result("Завдання 1", "відповідь_на_просунутий", answer)

    task1_results = st.session_state.results.get("Завдання 1", {})

    if (
        task1_results.get("відповідь_на_звичайний")
        and task1_results.get("відповідь_на_просунутий")
    ):
        if st.button("Порівняти відповіді", key="task1_compare_button"):
            compare_prompt = (
                "Порівняй дві відповіді на той самий текст. "
                "Оціни точність, повноту, структуру та відповідність запиту. "
                "Поясни, як вплинуло формулювання prompt.\n\n"
                "Відповідь на простий prompt:\n"
                f"{task1_results['відповідь_на_звичайний']}\n\n"
                "Відповідь на просунутий prompt:\n"
                f"{task1_results['відповідь_на_просунутий']}"
            )
            comparison = ask_model("Порівняння prompt", compare_prompt)
            if comparison:
                save_result("Завдання 1", "порівняння", comparison)


# ============================================================
# ЗАВДАННЯ 2. ДЕКОМПОЗИЦІЯ
# ============================================================

with tabs[1]:
    st.header("Завдання 2. Декомпозиція складної задачі")
    st.write("Створення тестових запитань одним prompt і в кілька етапів.")

    text_for_quiz = st.text_area(
        "Текст для створення тесту",
        value=SHORT_TEXT,
        height=180,
        key="task2_text"
    )

    one_prompt = (
        "На основі тексту створи п’ять тестових запитань. "
        "Для кожного наведи чотири варіанти відповіді (А, Б, В, Г), "
        "познач правильну відповідь і коротко її поясни. "
        "Не додавай фактів, яких немає в тексті.\n\n"
        f"Текст:\n{text_for_quiz}"
    )

    if st.button("Створити тест одним запитом", key="task2_one_prompt_button"):
        answer = ask_model("Один загальний prompt", one_prompt)
        if answer:
            save_result("Завдання 2", "один_prompt", answer)

    st.divider()
    st.subheader("Варіант із декомпозицією")

    if st.button("Виконати три етапи", key="task2_decomposition_button"):
        facts_prompt = (
            "Виділи з тексту п’ять ключових понять або фактів, "
            "які можна використати для тесту. Відповідь подай списком. "
            "Використовуй лише те, що прямо зазначено в тексті.\n\n"
            f"Текст:\n{text_for_quiz}"
        )

        facts = ask_model("Етап 1 — поняття та факти", facts_prompt)

        if facts:
            save_result("Завдання 2", "поняття_та_факти", facts)

            questions_prompt = (
                "Створи п’ять тестових запитань із чотирма варіантами "
                "відповіді на основі тексту й ключових фактів. "
                "Правильна відповідь має бути прямо підтверджена текстом. "
                "Не підсилюй значення слів: якщо в тексті сказано «швидко», "
                "не замінюй це на «негайно». Поки що не позначай правильні "
                "відповіді.\n\n"
                f"Текст:\n{text_for_quiz}\n\n"
                f"Ключові поняття та факти:\n{facts}"
            )

            questions = ask_model(
                "Етап 2 — тестові запитання",
                questions_prompt
            )

            if questions:
                save_result("Завдання 2", "тестові_запитання", questions)

                answer_key_prompt = (
                    "Перевір кожне запитання й варіант відповіді за "
                    "початковим текстом. Для кожного вкажи правильну "
                    "літеру та пояснення. Якщо відповідь не підтверджується "
                    "текстом або формулювання перебільшує сказане, "
                    "зазнач це й виправ запитання. Наприклад, «швидко» "
                    "не означає обов’язково «негайно».\n\n"
                    f"Початковий текст:\n{text_for_quiz}\n\n"
                    f"Запитання:\n{questions}"
                )

                answer_key = ask_model(
                    "Етап 3 — перевірка запитань і ключ відповідей",
                    answer_key_prompt
                )

                if answer_key:
                    save_result("Завдання 2", "ключ_відповідей", answer_key)

    task2_results = st.session_state.results.get("Завдання 2", {})

    if task2_results.get("один_prompt") and task2_results.get("ключ_відповідей"):
        if st.button(
            "Порівняти один prompt і декомпозицію",
            key="task2_compare_button"
        ):
            comparison_prompt = (
                "Порівняй тест, створений одним prompt, із тестом, створеним "
                "у три етапи. Оціни точність, повноту, структуру та те, "
                "чи підтверджуються відповіді початковим текстом. "
                "Зроби короткий висновок про користь декомпозиції.\n\n"
                f"Один prompt:\n{task2_results['один_prompt']}\n\n"
                f"Декомпозиція — ключ відповідей:\n"
                f"{task2_results['ключ_відповідей']}"
            )
            comparison = ask_model("Порівняння підходів", comparison_prompt)
            if comparison:
                save_result("Завдання 2", "порівняння", comparison)


# ============================================================
# ЗАВДАННЯ 3. ІМІТАЦІЯ REACT
# ============================================================

with tabs[2]:
    st.header("Завдання 3. Імітація ReAct")

    react_text = st.text_area(
        "Текст для аналізу",
        value=(
            "Навчальний застосунок пропонує студентам персоналізовані вправи. "
            "Автор стверджує, що персоналізація може підвищити зацікавленість "
            "у навчанні. У тексті не наведено результатів дослідження, "
            "які підтверджували б це твердження."
        ),
        height=150,
        key="task3_text"
    )

    react_prompt = (
        "Проаналізуй текст і відокрем інформацію, прямо наведену в ньому, "
        "від висновків або припущень автора.\n\n"
        "Подай результат у такій послідовності:\n"
        "1. План із трьох коротких кроків.\n"
        "2. Таблиця тверджень і їхнього типу.\n"
        "3. Перевірка класифікацій за текстом.\n"
        "4. Короткий результат.\n"
        "Не додавай фактів поза текстом. Подай короткий план, "
        "а не приховані міркування.\n\n"
        f"Текст:\n{react_text}"
    )

    if st.button("Виконати ReAct-запит", key="task3_button"):
        answer = ask_model("ReAct", react_prompt)
        if answer:
            save_result("Завдання 3", "prompt", react_prompt)
            save_result("Завдання 3", "результат", answer)


# ============================================================
# ЗАВДАННЯ 4. JSON
# ============================================================

with tabs[3]:
    st.header("Завдання 4. Структурований результат у JSON")

    json_prompt = (
        "Проаналізуй текст про використання ШІ в освіті. "
        "Поверни лише JSON-об’єкт із полями:\n"
        "- topic: тема;\n"
        "- key_ideas: масив із трьох ключових ідей;\n"
        "- keywords: масив із трьох ключових понять;\n"
        "- conclusion: короткий висновок.\n\n"
        f"Текст:\n{SHORT_TEXT}"
    )

    if st.button("Створити й перевірити JSON", key="task4_button"):
        raw_json = ask_model(
            "JSON-відповідь",
            json_prompt,
            response_format={"type": "json_object"}
        )

        if raw_json:
            try:
                parsed_json = json.loads(raw_json)
                required_fields = {
                    "topic",
                    "key_ideas",
                    "keywords",
                    "conclusion"
                }

                missing_fields = required_fields - set(parsed_json.keys())

                if missing_fields:
                    st.warning(
                        f"JSON розібрано, але бракує полів: "
                        f"{', '.join(sorted(missing_fields))}"
                    )
                else:
                    st.success("JSON коректний, усі потрібні поля є.")

                st.json(parsed_json)
                save_result("Завдання 4", "prompt", json_prompt)
                save_result("Завдання 4", "результат_json", raw_json)
                save_result("Завдання 4", "розібрані_дані", parsed_json)

            except json.JSONDecodeError as error:
                st.error(f"Не вдалося розібрати JSON: {error}")


# ============================================================
# ЗАВДАННЯ 5. РОБОТА З ВЕЛИКИМ КОНТЕКСТОМ
# ============================================================

with tabs[4]:
    st.header("Завдання 5. Робота з великим контекстом і chunking")

    uploaded_document = st.file_uploader(
        "Завантаж large_document.txt або вибери інший TXT-файл",
        type=["txt"],
        key="task5_file"
    )

    if uploaded_document is not None:
        document_text = uploaded_document.getvalue().decode(
            "utf-8",
            errors="replace"
        )
        document_name = uploaded_document.name
    elif DOCUMENT_PATH.exists():
        document_text = DOCUMENT_PATH.read_text(encoding="utf-8")
        document_name = DOCUMENT_PATH.name
    else:
        document_text = ""
        document_name = ""

    if document_text.strip():
        word_count = len(document_text.split())
        st.caption(
            f"Документ: {document_name} · Слів: {word_count}"
        )

        chunk_size = st.number_input(
            "Розмір одного фрагмента у словах",
            min_value=100,
            max_value=1000,
            value=300,
            step=50,
            key="task5_chunk_size"
        )

        words = document_text.split()
        chunks = [
            " ".join(words[index:index + int(chunk_size)])
            for index in range(0, len(words), int(chunk_size))
        ]

        st.caption(f"Після поділу утвориться фрагментів: {len(chunks)}")

        if st.button(
            "Узагальнити весь текст одним запитом",
            key="task5_full_button"
        ):
            full_prompt = (
                "Узагальни документ українською мовою. "
                "Збережи головну тему, ключові ідеї та важливі обмеження. "
                "Не додавай інформації, якої немає в документі. "
                "Подай результат 5–8 пунктами.\n\n"
                f"Документ:\n{document_text}"
            )

            answer = ask_model("Узагальнення без chunking", full_prompt)
            if answer:
                save_result("Завдання 5", "файл", document_name)
                save_result("Завдання 5", "кількість_слів", word_count)
                save_result("Завдання 5", "без_chunking", answer)

        if st.button(
            "Поділити на chunks та узагальнити",
            key="task5_chunks_button"
        ):
            chunk_summaries = []

            for index, chunk in enumerate(chunks, start=1):
                chunk_prompt = (
                    "Стисло узагальни цей фрагмент у 2–3 реченнях. "
                    "Збережи важливі факти й не додавай зовнішньої інформації.\n\n"
                    f"Фрагмент:\n{chunk}"
                )

                summary = ask_model(
                    f"Узагальнення фрагмента {index} з {len(chunks)}",
                    chunk_prompt
                )

                if not summary:
                    break

                chunk_summaries.append(summary)

            if len(chunk_summaries) == len(chunks):
                combined = "\n\n".join(
                    f"Фрагмент {index}: {summary}"
                    for index, summary in enumerate(chunk_summaries, start=1)
                )

                final_prompt = (
                    "Об’єднай узагальнення фрагментів у цілісне узагальнення "
                    "початкового документа. Прибери повтори, збережи ключові "
                    "ідеї, обмеження та важливі деталі.\n\n"
                    f"Узагальнення фрагментів:\n{combined}"
                )

                final_summary = ask_model(
                    "Загальне узагальнення після chunking",
                    final_prompt
                )

                if final_summary:
                    save_result(
                        "Завдання 5",
                        "кількість_chunks",
                        len(chunks)
                    )
                    save_result(
                        "Завдання 5",
                        "узагальнення_chunks",
                        chunk_summaries
                    )
                    save_result(
                        "Завдання 5",
                        "після_chunking",
                        final_summary
                    )

        task5_results = st.session_state.results.get("Завдання 5", {})

        if (
            task5_results.get("без_chunking")
            and task5_results.get("після_chunking")
        ):
            if st.button(
                "Порівняти узагальнення",
                key="task5_compare_button"
            ):
                comparison_prompt = (
                    "Порівняй два узагальнення одного документа. "
                    "Оціни повноту, точність, збереження важливої інформації, "
                    "структурованість і можливі пропуски. "
                    "Не стверджуй, що варіант не має пропусків, якщо це "
                    "не можна підтвердити за текстом.\n\n"
                    f"Без chunking:\n{task5_results['без_chunking']}\n\n"
                    f"Після chunking:\n{task5_results['після_chunking']}"
                )

                comparison = ask_model(
                    "Порівняння результатів chunking",
                    comparison_prompt
                )

                if comparison:
                    save_result("Завдання 5", "порівняння", comparison)
    else:
        st.info(
            "Поклади large_document.txt поруч із app.py "
            "або завантаж TXT-файл вище."
        )


# ============================================================
# ЗАВДАННЯ 6. TEMPERATURE ТА TOP-P
# ============================================================

with tabs[5]:
    st.header("Завдання 6. Дослідження параметрів генерації")

    generation_prompt = st.text_area(
        "Один і той самий prompt для всіх запусків",
        value=(
            "Запропонуй три практичні ідеї, як студент може використати "
            "штучний інтелект для підготовки до іспиту. Для кожної ідеї "
            "додай коротке пояснення."
        ),
        height=100,
        key="task6_prompt"
    )

    col1, col2 = st.columns(2)

    with col1:
        if st.button(
            "Запустити temperature: 0, 0.5, 1",
            key="task6_temperature_button"
        ):
            temperature_results = {}

            for temperature in [0, 0.5, 1]:
                answer = ask_model(
                    f"Temperature = {temperature}",
                    generation_prompt,
                    temperature=temperature
                )

                if answer:
                    temperature_results[str(temperature)] = answer

            if len(temperature_results) == 3:
                save_result(
                    "Завдання 6",
                    "спільний_prompt",
                    generation_prompt
                )
                save_result(
                    "Завдання 6",
                    "temperature",
                    temperature_results
                )

    with col2:
        if st.button(
            "Запустити top-p: 0.5, 0.8, 1.0",
            key="task6_top_p_button"
        ):
            top_p_results = {}

            for top_p in [0.5, 0.8, 1.0]:
                answer = ask_model(
                    f"top-p = {top_p}",
                    generation_prompt,
                    top_p=top_p
                )

                if answer:
                    top_p_results[str(top_p)] = answer

            if len(top_p_results) == 3:
                save_result(
                    "Завдання 6",
                    "спільний_prompt",
                    generation_prompt
                )
                save_result("Завдання 6", "top_p", top_p_results)

    st.caption(
        "Temperature і top-p перевіряються окремими серіями, "
        "щоб змінювати один параметр за раз."
    )


# ============================================================
# ЗАВДАННЯ 7. ПІДСУМКОВА ТАБЛИЦЯ
# ============================================================

with tabs[6]:
    st.header("Завдання 7. Загальне порівняння")

    approaches = [
        "Простий prompt",
        "Просунутий prompt",
        "Декомпозиція",
        "Chunking",
        "Temperature = 0",
        "Temperature = 0.5",
        "Temperature = 1",
        "top-p = 0.5",
        "top-p = 0.8",
        "top-p = 1.0"
    ]

    if "rating_table" not in st.session_state:
        st.session_state.rating_table = pd.DataFrame({
            "Підхід": approaches,
            "Якість": [3] * len(approaches),
            "Повнота": [3] * len(approaches),
            "Стабільність": [3] * len(approaches),
            "Креативність": [3] * len(approaches)
        })

    st.write(
        "Оціни кожен підхід за шкалою від 1 до 5, спираючись на результати "
        "у попередніх вкладках."
    )

    with st.form("task7_rating_form"):
        edited_table = st.data_editor(
            st.session_state.rating_table,
            hide_index=True,
            use_container_width=True,
            disabled=["Підхід"],
            column_config={
                "Якість": st.column_config.NumberColumn(
                    min_value=1, max_value=5, step=1
                ),
                "Повнота": st.column_config.NumberColumn(
                    min_value=1, max_value=5, step=1
                ),
                "Стабільність": st.column_config.NumberColumn(
                    min_value=1, max_value=5, step=1
                ),
                "Креативність": st.column_config.NumberColumn(
                    min_value=1, max_value=5, step=1
                )
            }
        )

        conclusion = st.text_area(
            "Загальний висновок",
            placeholder=(
                "Напиши, які техніки покращили відповідь, "
                "коли потрібні декомпозиція та chunking, "
                "і як параметри вплинули на генерацію."
            )
        )

        save_table = st.form_submit_button("Зберегти таблицю та висновок")

    if save_table:
        st.session_state.rating_table = edited_table
        save_result(
            "Завдання 7",
            "підсумкова_таблиця",
            edited_table.to_dict(orient="records")
        )
        save_result("Завдання 7", "висновок", conclusion)
        st.success("Таблицю та висновок збережено у lab4_results.json.")

    saved_table = st.session_state.results.get("Завдання 7", {}).get(
        "підсумкова_таблиця"
    )

    if saved_table:
        st.subheader("Збережена підсумкова таблиця")
        st.dataframe(saved_table, use_container_width=True)


# ------------------------------------------------------------
# Інформація про файл результатів
# ------------------------------------------------------------

st.divider()
st.caption(
    "Результати зберігаються в lab4_results.json у папці з app.py."
)