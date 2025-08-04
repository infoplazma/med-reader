"""
PromptBuilder.py
Этот скрипт генерирует промпты на основе заданного шаблона.
- Если TEMPLATE_PATH указан, шаблон загружается из файла.
- В шаблоне можно использовать комментарии, экранируемые символом COMM_SYMBOL,
  такие строки не будут включены в итоговый промпт, но сохранятся в файле шаблона.
- Файлы с данными загружаются автоматически по указанным в шаблоне путям.
- Сгенерированные промпты сохраняются в папке PROMPTS_DIR,
  при этом последний промпт получает суффикс _last.
- Шаблоны сохраняются в папке TEMPLATES_DIR аналогично промптам,
  при этом последний шаблон получает суффикс _last.
"""

import os
import logging
import re

# Настройка логирования
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# Константы
PROMPTS_DIR = "HotPrompts"  # Папка для сохранения промптов
TEMPLATES_DIR = "HotTemplates"  # Папка для сохранения шаблонов
DEFAULT_PROMPT_FILENAME = "hot-prompt"  # Базовое имя файла промпта
DEFAULT_TEMPLATE_FILENAME = "hot-template"  # Базовое имя файла шаблона
TEMPLATE_PATH = r"HotTemplate.txt"  # Укажите путь к файлу с шаблоном или None
DEFAULT_TEMPLATE = "Используя данные из [[file.json]], ответь, учитывая [[..\\data\\file.py]]."
COMM_SYMBOL = "::"  # Символ начала комментария


def load_text(file_path):
    """Загружает текст из указанного файла с обработкой ошибок."""
    full_path = os.path.normpath(os.path.abspath(file_path))
    logging.info(f"Проверяем путь: {full_path}")

    if not os.path.exists(full_path):
        logging.warning(f"Файл {full_path} не найден")
        return f"[Файл {full_path} не найден]"

    try:
        with open(full_path, 'r', encoding='utf-8') as file:
            return file.read()
    except Exception as e:
        logging.error(f"Ошибка при чтении файла {full_path}: {e}")
        return f"[Ошибка при чтении файла {full_path}]"


def preprocess_template(template):
    """Удаляет комментарии из шаблона перед генерацией промпта."""
    return "\n".join([line for line in template.split("\n") if not line.strip().startswith(COMM_SYMBOL)])


def create_prompt(template):
    """Создает промпт, заменяя пути на содержимое файлов без комментариев."""
    template = preprocess_template(template)  # Удаляем комментарии перед обработкой

    def replace_path(match):
        file_content = load_text(match.group(1))
        filtered_content = "\n".join([line for line in file_content.split("\n") if not line.strip().startswith(COMM_SYMBOL)])
        return filtered_content

    return re.sub(r'\[\[(.*?)\]\]', replace_path, template)


def save_prompt(prompt):
    """Сохраняет сгенерированные промпты в папку, последний получает суффикс _last."""
    os.makedirs(PROMPTS_DIR, exist_ok=True)

    # Путь для последнего промпта
    last_prompt_path = os.path.join(PROMPTS_DIR, f"{DEFAULT_PROMPT_FILENAME}_last.txt")

    # Определяем имя нового промпта с индексом
    index = 1
    while True:
        prompt_path = os.path.join(PROMPTS_DIR, f"{DEFAULT_PROMPT_FILENAME}_{index}.txt")
        if not os.path.exists(prompt_path):
            break
        index += 1

    try:
        # Сохраняем текущий промпт в новый файл
        with open(prompt_path, 'w', encoding='utf-8') as file:
            file.write(prompt)

        # Также обновляем последний промпт
        with open(last_prompt_path, 'w', encoding='utf-8') as file:
            file.write(prompt)

        logging.info(f"Сгенерированный промпт сохранен в {prompt_path}")
        logging.info(f"Последний промпт обновлен в {last_prompt_path}")
    except Exception as e:
        logging.error(f"Ошибка при сохранении промпта: {e}")


def save_template(template):
    """Сохраняет шаблоны в папку, последний получает суффикс _latest."""
    os.makedirs(TEMPLATES_DIR, exist_ok=True)

    # Путь для последнего шаблона
    last_template_path = os.path.join(TEMPLATES_DIR, f"{DEFAULT_TEMPLATE_FILENAME}_latest.txt")

    # Определяем имя нового шаблона с индексом
    index = 1
    while True:
        template_path = os.path.join(TEMPLATES_DIR, f"{DEFAULT_TEMPLATE_FILENAME}_{index}.txt")
        if not os.path.exists(template_path):
            break
        index += 1

    try:
        # Сохраняем текущий шаблон в новый файл
        with open(template_path, 'w', encoding='utf-8') as file:
            file.write(template)

        # Также обновляем последний шаблон
        with open(last_template_path, 'w', encoding='utf-8') as file:
            file.write(template)

        logging.info(f"Шаблон сохранен в {template_path}")
        logging.info(f"Последний шаблон обновлен в {last_template_path}")
    except Exception as e:
        logging.error(f"Ошибка при сохранении шаблона: {e}")


if __name__ == "__main__":
    # Загружаем шаблон из файла, если TEMPLATE_PATH указан
    if TEMPLATE_PATH:
        template = load_text(TEMPLATE_PATH)  # Оставляем комментарии в шаблоне
    else:
        template = DEFAULT_TEMPLATE  # Используем шаблон по умолчанию

    # Сохранение шаблона
    save_template(template)

    # Генерация промпта
    prompt = create_prompt(template)

    # Сохранение промпта в папку
    save_prompt(prompt)
