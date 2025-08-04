"""
Модуль для автоматического определения стилей (шрифт, размер, цвет) для заголовков различных уровней по заранее размеченным примерам.
Используется для построения графа знаний, структурирования содержимого PDF по стилям заголовков.

Функции:
- mark_spans_with_levels: маркирует уровень (level) для спанов, если они имеют marked_attr и их стиль совпадает
                            с эталонным для уровня. Совпадение только по (font, size)! Цвет не влияет.
- define_level_styles: ищет и сохраняет стили для заголовков разного уровня в указанных PDF по разметке в поле "level".
"""
from typing import Any, Tuple, List, Dict

from tqdm import tqdm

from pdf2graph.utils import get_style


def mark_spans_with_levels(
        spans: List[Dict[str, Any]],
        marked_attr: str = "is_heading"
) -> Tuple[List[Dict[str, Any]], Dict[int, List[Dict[str, Any]]]]:
    """
    Маркирует уровень (level) для спанов, если они имеют marked_attr и их стиль совпадает с эталонным для уровня.
    Совпадение только по (font, size)! Цвет не влияет.

    :param spans: Список спанов (dict), каждый содержит минимум page_number, text, стиль и marked_attr.
    :param marked_attr: Имя булевого атрибута, которым уже помечены спаны как кандидаты на заголовки.
    :return: список спанов с добавленным атрибутом "level" для совпадающих

    """
    # Маппинг: {(font, size): level}
    level_styles = define_level_styles(spans, marked_attr)

    for span in tqdm(spans, desc="Levels markup"):
        if span.get(marked_attr, False):
            style = get_style(span)
            key = (style.get("font"), style.get("size"))
            if key in level_styles:
                span["level"] = level_styles[key]
    return spans


def define_level_styles(spans: List[Dict[str, Any]],
                        marked_attr: str = "is_heading") -> Dict[Tuple[str, float], int]:
    """
    Для всех спанов, где marked_attr=True, собирает (font, size), группирует по size.
    Заголовки с одинаковым size, но разными font относятся к одному уровню.
    Возвращает словарь: {(font, size): level, ...}, где level=1 — самый большой size.
    """
    # Собираем только помеченные спаны
    heading_spans = [span for span in spans if span.get(marked_attr, False)]

    # Находим все уникальные размеры
    unique_sizes = sorted({span["size"] for span in heading_spans}, reverse=True)  # большие — первыми

    # Назначаем level (1 — самый большой size)
    size_to_level = {size: idx + 1 for idx, size in enumerate(unique_sizes)}

    # Формируем итоговую структуру
    result = {}
    for span in heading_spans:
        font = span["font"]
        size = span["size"]
        level = size_to_level[size]
        result[(font, size)] = level

    return result

#  ==== Пример использования ====
# if __name__ == "__main__":
#     from core.utils import pretty_print_json
#     from pdf2graph.examples.general_example import MAIN_EXAMPLES
#     from pdf2graph.preprocessing.span_parser import extract_spans
#     from pdf2graph.utils import filter_pdf_sources
#
#     sorted_heading_example = filter_pdf_sources(MAIN_EXAMPLES, ["Illustrated-Textbook-of-Paediatrics-6th-ed.pdf"])
#     level_styles = define_level_styles(sorted_heading_example)
#
#     print("=" * 180)
#     print("level_styles:")
#     pretty_print_json(level_styles)
