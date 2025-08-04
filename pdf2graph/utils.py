import re
import unicodedata
import json
from typing import Any, Tuple, List, Union, Dict
from collections import Counter


import joblib
from sklearn.base import BaseEstimator

from core.utils import save_json


def save_model(model: BaseEstimator, filepath: str) -> None:
    """
    Сохраняет обученную модель sklearn в файл.
    :param model: Обученная модель sklearn
    :param filepath: Путь к файлу для сохранения (например, './data/decision_tree.joblib')
    """
    joblib.dump(model, filepath)
    print(f"Модель сохранена в {filepath}")


def load_model(filepath: str) -> BaseEstimator:
    """
    Загружает модель sklearn из файла.
    :param filepath: Путь к файлу
    :return: Восстановленная модель
    """
    model = joblib.load(filepath)
    print(f"Модель загружена из {filepath}")
    return model


# Функция для загрузки JSON с преобразованием строковых ключей в числа
def load_inputs_from_json(filename):
    try:
        with open(filename, 'r', encoding='utf-8') as file:
            data = json.load(file)

        # Преобразование строковых ключей в числа для samples
        for source in data['sources']:
            samples = source['samples']
            source['samples'] = {int(k): v for k, v in samples.items()}

        print(f"Данные успешно загружены из {filename}")
        return data
    except Exception as e:
        print(f"Ошибка при загрузке: {e}")
        return None


def extract_samples(inputs: dict, pdf_path: str) -> dict:
    for source in inputs["sources"]:
        if pdf_path == source["pdf_path"]:
            return source["samples"]

    raise ValueError(f"Неверно указан pdf_path: '{pdf_path}'")


def get_style(span: dict) -> Dict:
    return {k: span[k] for k in ['color', 'font', 'size'] if k in span}


def filter_pdf_sources(heading_examples: Dict[str, Any], pdf_list: List[str]) -> Dict:
    """
    Фильтрует PDF-источники из структуры HEADING_EXAMPLES по заданному списку PDF-файлов.

    Args:
        pdf_list: Список имен PDF-файлов для фильтрации.
        heading_examples: Структура данных с источниками и их метаданными.

    Returns:
        Отфильтрованная структура, содержащая только указанные PDF-файлы.
    """

    # Создаем копию структуры для сохранения исходных данных
    filtered_data: Dict[str, Union[str, List[Dict[str, Union[str, Dict[int, List[str]]]]]]] = {
        "src_dir": heading_examples["src_dir"],
        "sources": []
    }

    # Проходим по всем источникам в структуре
    for source in heading_examples["sources"]:
        # Проверяем, есть ли PDF-файл в переданном списке
        if source["pdf_path"] in pdf_list:
            filtered_data["sources"].append(source)

    return filtered_data


def sort_spans_by_page_number(spans: List[Dict]) -> List[Dict]:
    """
    Сортирует список спанов по возрастанию номера страницы (page_number).

    :param spans: Список спанов (каждый спан — словарь с ключом "page_number").
    :return: Новый отсортированный список спанов.
    """
    return sorted(spans, key=lambda span: span.get("page_number", 0))


def split_spans_by_page(spans: List[Dict], page_number: int) -> Tuple[List[Dict], List[Dict]]:
    """
    Делит список спанов на две части: до первого появления заданной страницы и начиная с неё.

    :param spans: список спанов (каждый спан — словарь с минимум ключом "page_number").
    :param page_number: номер страницы, с которой начинается разрез.
    :return: кортеж из двух списков:
        - первый список: все спаны до первого спана с page_number,
        - второй список: начиная с первого спана с page_number и до конца.
        Если спаны с такой страницей не найдены — возвращает ([], spans).
    Пример:
        split_spans_by_page(10, spans)
        # -> ([...спаны до 10 страницы...], [...начиная с первой десятой и далее...])
    """
    for i, span in enumerate(spans):
        if span.get("page_number") == page_number:
            # Разбиваем на две части: до и начиная с i-го (включительно)
            return spans[:i], spans[i:]
    # Если не найдено ни одного такого спана
    return [], spans


def normalize_text(text: str) -> str:
    """
    Приводит строку заголовка к нормализованному виду для поиска.
    - Удаляет невидимые символы (\t, \n, \r, \x00-\x1f)
    - Приводит к нижнему регистру
    - Убирает лишние пробелы и повторяющиеся пробелы
    """
    if not text:
        return ""
    # Удалить управляющие символы (все до 0x20), табы, новые строки и т.д.
    text = ''.join(ch if ch >= ' ' else ' ' for ch in text)
    # Удалить Unicode-контрольные символы
    text = ''.join(ch for ch in text if unicodedata.category(ch)[0] != "C")
    # Привести к lower-case
    text = text.lower()
    # Убрать лишние пробелы
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def get_main_text_properties(all_spans: List[Dict[str, Any]]) -> Dict[str, any]:
    """
    Определяет размер шрифта и цвет основного текста на основе частоты их появления.
    Возвращает словарь с наиболее частыми размером шрифта и цветом.
    {'color': '#000000', 'font': 'Calibri', 'size': 9.960000038146973}
    """
    font_sizes = []
    fonts = []
    colors = []

    # Собираем все размеры шрифта и цвета из спанов
    for span in all_spans:
        font_sizes.append(span["size"])
        fonts.append(span["font"])
        colors.append(span["color"])

    # Подсчитываем частоту
    size_counter = Counter(font_sizes)
    font_counter = Counter(fonts)
    color_counter = Counter(colors)

    # Определяем наиболее частые значения
    main_font_size = size_counter.most_common(1)[0][0] if size_counter else None
    main_font = font_counter.most_common(1)[0][0] if font_counter else None
    main_color = color_counter.most_common(1)[0][0] if color_counter else None

    return {
        "size": main_font_size,
        "font": main_font,
        "color": main_color
    }
