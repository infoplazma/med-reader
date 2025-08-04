import re
from typing import Any, Tuple, Dict, List, Union
from collections import defaultdict, Counter
import math


def extract_headers_from_spans(
    spans: List[Dict],
    main_text_props: Dict[str, Union[float, str]]
) -> Dict[Tuple[str, float, str], Dict[str, int]]:
    """
    Extract probable headers from a list of normalized text spans based on main text properties.

    Headers are spans with a font size not smaller than the main text size. If the size equals the main text size,
    at least one of font or color must differ from the main text properties. The output is a dictionary where keys
    are tuples of (font, size, color) for header spans, and values are dictionaries mapping header texts to their counts.

    Args:
        spans (List[Dict]): List of normalized span dictionaries, each containing
                            'text' (str), 'size' (float), 'font' (str), 'color' (str in HEX format),
                            'background_color' (str), 'bbox' (List[float]), 'page_number' (int).
        main_text_props (Dict[str, Union[float, str]]): Dictionary with main text properties, containing
                                                       'size' (float), 'font' (str), and 'color' (str in HEX format).

    Returns:
        Dict[Tuple[str, float, str], Dict[str, int]]: Dictionary mapping (font, size, color) tuples to dictionaries
                                                      of header texts and their occurrence counts.

    Raises:
        ValueError: If main_text_props lacks required keys or has invalid types, or if spans list is empty.
    """
    # Validate main_text_props
    required_keys = {"size", "font", "color"}
    if not all(key in main_text_props for key in required_keys):
        raise ValueError(f"main_text_props must contain keys: {required_keys}")
    if not isinstance(main_text_props["size"], (int, float)):
        raise ValueError("main_text_props['size'] must be a number")
    if not isinstance(main_text_props["font"], str):
        raise ValueError("main_text_props['font'] must be a string")
    if not isinstance(main_text_props["color"], str) or not main_text_props["color"].startswith("#"):
        raise ValueError("main_text_props['color'] must be a HEX color string")

    main_size = float(main_text_props["size"])
    main_font = main_text_props["font"]
    main_color = main_text_props["color"]

    # Validate spans
    if not spans:
        raise ValueError("Spans list is empty")

    # Initialize result dictionary
    headers: Dict[Tuple[str, float, str], Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    # Process spans
    for span in spans:
        # Validate span
        if not all(key in span for key in ["text", "size", "font", "color"]):
            continue
        if not span["text"] or not isinstance(span["size"], (int, float)):
            continue

        span_size = float(span["size"])
        span_font = span["font"]
        span_color = span["color"]

        # Check if span is a potential header
        is_header = False
        if span_size > main_size:
            is_header = True
        elif math.isclose(span_size, main_size, rel_tol=1e-5):
            if span_font != main_font or span_color != main_color:
                is_header = True

        if is_header:
            key = (span_font, round(span_size, 2), span_color)
            headers[key][span["text"]] += 1

    # Convert defaultdict to regular dict for output
    return {k: dict(v) for k, v in headers.items()}


def trim_style_dict(style_dict, top_k=10, min_items=1, main_text_props=None):
    """
    Обрезает style_dict:
    - оставляет не более top_k самых частых элементов в каждом стиле
    - убирает стили с числом элементов < min_items
    - игнорирует стили с размером шрифта меньше основного текста (если main_text_props задан)
    """
    trimmed = {}
    min_size = main_text_props["size"] if main_text_props else 0

    for style, counter in style_dict.items():
        font, size, color = style
        if size < min_size:
            continue  # ❌ не может быть заголовком

        most_common = Counter(counter).most_common(top_k)
        if len(most_common) >= min_items:
            trimmed[style] = dict(most_common)

    return trimmed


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
    main_font = font_counter.most_common(1)[0][0] if size_counter else None
    main_color = color_counter.most_common(1)[0][0] if color_counter else None

    return {
        "size": main_font_size,
        "font": main_font,
        "color": main_color
    }


def is_valid_heading(text):
    if len(text) < 3:
        return False
    if not re.search(r"[A-Za-zА-Яа-я]", text):
        return False
    if re.fullmatch(r"[\W_]+", text):
        return False
    return True


def normalize_text(text: str) -> str:
    """Нормализует текст для сравнения: удаляет лишние пробелы и приводит к нижнему регистру."""
    return re.sub(r'\s+', ' ', text.strip()).lower()


if __name__ == "__main__":
    import os
    from core.utils import custom_print, create_local_logger
    from block_parser.block_fun.pdf_span_parser import get_all_spans

    DIR = "../../data/books/en_ext"
    PDF_FILE = "Easy Paediatrics.pdf"
    PDF_FILE = "Guide-to-Common-Childhood-Infections-2023_Final-Approved.pdf"

    pdf_path = os.path.join(DIR, PDF_FILE)
    PAGES = [6]

    print(f"{PDF_FILE}\n")
    print("=" * 180)
    print("Getting spans...")

    spans = get_all_spans(pdf_path, PAGES)
    custom_print("All spans:", spans, width=180)

    main_text_props = get_main_text_properties(spans)
    print("\n", f"{main_text_props = }")

    raw_styles = extract_headers_from_spans(spans, main_text_props)
    custom_print("raw_styles:", raw_styles, width=180)

    # Обрезаем стили по частоте и длине
    trimmed_styles = trim_style_dict(raw_styles, min_items=1, top_k=10, main_text_props=main_text_props)
    custom_print("trimmed_styles:", trimmed_styles, width=180)
