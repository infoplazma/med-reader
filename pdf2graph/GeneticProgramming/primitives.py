"""
Универсальные и специфичные примитивы для DEAP GP, работающие с представлением:
span: dict, main_style: dict, given_area: tuple, block_spans: list[dict]
"""

from typing import Dict, Any, Tuple, List

THRESHOLD = 40  # порог близости к краю
KEYWORDS = ["chapter", "part", "section"]


# ==== Универсальные ====
# --- Логические
def if_then_else(condition: bool, out1: Any, out2: Any) -> Any:
    """Ветвление по типу (если condition - True, возвращаем out1, иначе out2)"""
    return out1 if condition else out2


def logical_and(a: bool, b: bool) -> bool:
    return a and b


def logical_or(a: bool, b: bool) -> bool:
    return a or b


def logical_not(a: bool) -> bool:
    return not a


# --- Геометрия на странице ---
def is_near_top(span: Dict, area: Tuple[float, float, float, float], threshold=THRESHOLD) -> bool:
    """Спан близко к верхнему краю (y_top ~ y0)?"""
    y_top = span["bbox"][1]
    y0 = area[1]
    return abs(y_top - y0) < threshold


def is_near_bottom(span: Dict, area: Tuple[float, float, float, float], threshold=THRESHOLD) -> bool:
    """Спан близко к нижнему краю (y_bottom ~ y1)?"""
    y_bottom = span["bbox"][3]
    y1 = area[3]
    return abs(y_bottom - y1) < threshold


def is_near_left(span: Dict, area: Tuple[float, float, float, float], threshold=THRESHOLD) -> bool:
    """Спан близко к левому краю (x_left ~ x0)?"""
    x_left = span["bbox"][0]
    x0 = area[0]
    return abs(x_left - x0) < threshold


def is_near_right(span: Dict, area: Tuple[float, float, float, float], threshold=THRESHOLD) -> bool:
    """Спан близко к правому краю (x_right ~ x1)?"""
    x_right = span["bbox"][2]
    x1 = area[2]
    return abs(x_right - x1) < threshold


# --- Стиль текста ---
def is_font_larger(span: Dict, main_style: Dict) -> bool:
    """Размер шрифта спана больше основного стиля?"""
    return float(span['size']) > float(main_style['size'])


def is_font_smaller(span: Dict, main_style: Dict) -> bool:
    """Размер шрифта спана меньше основного стиля?"""
    return float(span['size']) < float(main_style['size'])


def is_font_differs(span: Dict, main_style: Dict) -> bool:
    """Шрифт спана отличается от основного?"""
    return span['font'] != main_style['font']


def is_color_differs(span: Dict, main_style: Dict) -> bool:
    """Цвет текста спана отличается от основного?"""
    return span['color'].lower() != main_style['color'].lower()


def is_bold(span: Dict) -> bool:
    """Шрифт спана жирный?"""
    font = span['font'].lower()
    return "bold" in font or "black" in font


# --- Текстовые свойства ---
def contains_page_number(span: Dict) -> bool:
    """Текст спана — номер страницы?"""
    import re
    return bool(re.fullmatch(r'\d+', span['text'].strip()))


def is_single_char(span: Dict) -> bool:
    """Текст спана — 1 символ?"""
    return len(span['text'].strip()) == 1


def is_bullet_point(span: Dict) -> bool:
    """Текст спана — буллет/маркёр?"""
    text = span['text'].strip()
    return text in ['.', '•', '-', '–', '—']


def contains_keywords(span: Dict) -> bool:
    """Текст спана содержит ключевые слова?"""
    lower_text = span['text'].lower()
    return any(word in lower_text for word in KEYWORDS)


# --- Блоковые и групповые проверки ---
def block_is_footer(block_spans: List[Dict]) -> bool:
    """В блоке есть номер страницы и ключевое слово?"""
    has_number = any(contains_page_number(s) for s in block_spans)
    has_keyword = any(contains_keywords(s) for s in block_spans)
    return has_number and has_keyword


def block_contains_page_number(block_spans: List[Dict]) -> bool:
    return any(contains_page_number(s) for s in block_spans)


def block_contains_keyword(block_spans: List[Dict]) -> bool:
    return any(contains_keywords(s) for s in block_spans)


def block_count_spans(block_spans: List[Dict]) -> int:
    return len(block_spans)


def are_spans_on_one_vertical(block_spans: List[Dict], tolerance: float = 10.0) -> bool:
    """Все спаны блока примерно на одной вертикали (по x_left)?"""
    if not block_spans:
        return False
    xs = [s['bbox'][0] for s in block_spans]
    return (max(xs) - min(xs)) <= tolerance


def are_spans_on_one_horizontal(block_spans: List[Dict], tolerance: float = 10.0) -> bool:
    """Все спаны блока примерно на одной горизонтали (по y_top)?"""
    if not block_spans:
        return False
    ys = [s['bbox'][1] for s in block_spans]
    return (max(ys) - min(ys)) <= tolerance


# --- Промежуточные ---
def identity_dict(x: dict) -> dict:
    return x


def identity_tuple(x: tuple) -> tuple:
    return x


def identity_list(x: list) -> list:
    return x


# --- Терминалы ---
def return_footer(span: Dict) -> int:
    return 1


def return_non_footer(span: Dict) -> int:
    return 0
