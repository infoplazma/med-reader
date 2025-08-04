"""
Модуль для векторизации данных PDF-спанов (span) и сопутствующих структур для задач машинного обучения.

Функциональность:
- Преобразует сложные структуры данных (span, main_style, given_area, block_spans) из PDF-разметки в числовые numpy-вектора.
- Поддерживает кастомные признаки (размер, шрифт, жирность, цвет, bbox, позиция, наличие ключевых слов и т.д.).
- Реализует mean/max pooling для переменного числа спанов в блоке.
- Включает функции для сохранения и загрузки векторизованных датасетов в формате .npz.

Может использоваться как для обучения моделей (деревья, GP, леса), так и для инференса/предикта.
"""

import re
import hashlib
from typing import Any, Tuple, List, Dict, Optional
import numpy as np


def vectorize_sample_list(
        sample_list: List[Tuple[Dict[str, Any], Dict[str, Any], List[float], List[Dict[str, Any]]]],
        keywords: Optional[List[str]] = None,
        use_extended_samples: bool = True
) -> List[np.ndarray]:
    """
    Векторизует список samples (обычно — результаты функции prepare_sample_list) в список numpy-векторов.
    :param sample_list: Список samples, где каждый sample — это (span, main_style, given_area, block_spans).
    :param keywords: (опционально) Список ключевых слов для учета в признаках.
    :param use_extended_samples Расширяет вектор свойствами со страницы
    :return: Список numpy-векторов (один вектор на sample).
    """
    if use_extended_samples:
        return [vectorize_extended_sample(sample, keywords) for sample in extend_samples(sample_list)]
    else:
        return [vectorize_sample(sample, keywords) for sample in sample_list]


def vectorize_sample(
        sample: Tuple[Dict[str, Any], Dict[str, Any], List[float], List[Dict[str, Any]]],
        keywords: Optional[List[str]] = None
) -> np.ndarray:
    """
    Векторизация одного sample: (span, main_style, given_area, block_spans).
    :param sample: Кортеж (span, main_style, given_area, block_spans).
    :param keywords: Список ключевых слов (или None).
    :return: numpy-вектор признаков.
    """
    span, main_style, given_area, block_spans = sample
    v_span = vectorize_span(span, keywords)
    v_main_style = vectorize_main_style(main_style)
    v_area = vectorize_given_area(given_area)
    v_blocks = vectorize_block_spans(block_spans, keywords)
    return np.concatenate([v_span, v_main_style, v_area, v_blocks])


def vectorize_extended_sample(
        sample: Tuple[Dict[str, Any], Dict[str, Any], List[float], List[Dict[str, Any]]],
        keywords: Optional[List[str]] = None
) -> np.ndarray:
    """
    Векторизация одного sample: (span, main_style, given_area, block_spans).
    :param sample: Кортеж (span, main_style, given_area, block_spans).
    :param keywords: Список ключевых слов (или None).
    :return: numpy-вектор признаков.
    """
    span, main_style, given_area, block_spans, v_pages = sample
    v_span = vectorize_span(span, keywords)
    v_main_style = vectorize_main_style(main_style)
    v_area = vectorize_given_area(given_area)
    v_blocks = vectorize_block_spans(block_spans, keywords)
    return np.concatenate([v_span, v_main_style, v_area, v_blocks, v_pages])


def vectorize_span(span: Dict[str, Any], keywords: Optional[List[str]] = None) -> np.ndarray:
    """
    Векторизация одного спана (текстового блока).
    Фичи: размер, шрифт (хэшируется в int), жирность, цвет, bbox, page, block, line, длина текста, word_count,
    наличие номера страницы, буллеты, наличие ключевых слов, тип символов, наличие буллета в тексте, upper-case и т.д.
    :param span: dict c параметрами спана.
    :param keywords: список ключевых слов (опционально).
    :return: numpy-вектор признаков для спана.
    """
    text = str(span.get("text", ""))
    size = float(span.get("size", 0.0))
    font = str(span.get("font", ""))
    # color = float(span.get("color", 0))
    bbox = [float(x) for x in span.get("bbox", [0.0, 0.0, 0.0, 0.0])]
    page_number = float(span.get("page_number", 0))
    block_index = float(span.get("block_index", 0))
    line_index = float(span.get("line_index", 0))
    text_len = float(len(text))
    word_count = len(text.split())
    contains_page_number = int(bool(re.fullmatch(r'\d+', text.strip())))
    contains_keywords = int(any(word in text.lower() for word in (keywords or [])))
    is_bullet_point = int(text.strip() in {'.', '•', '-', '–', '—'})
    # font_idx = abs(hash(font)) % 10_000 if font else 0
    font_idx = int(hashlib.md5(font.encode()).hexdigest(), 16) % 10_000
    font_lower = font.lower()
    is_bold = int("bold" in font_lower or "black" in font_lower)
    # Дополнительные признаки текста
    is_alpha = 1 if any(c.isalpha() for c in text) else 0
    is_digit = 1 if any(c.isdigit() for c in text) else 0
    contains_bullet_point = 1 if any(c in {'.', '•', '-', '–', '—'} for c in text) else 0
    is_upper = 1 if text and text[0].strip().isupper() else 0
    return np.array([
        size,
        font_idx,
        is_bold,
        # color,
        *bbox,
        page_number,
        block_index,
        line_index,
        text_len,
        word_count,
        contains_page_number,
        is_bullet_point,
        contains_keywords,
        is_alpha,
        is_digit,
        contains_bullet_point,
        is_upper
    ], dtype=np.float32)


def vectorize_main_style(main_style: Dict[str, Any]) -> np.ndarray:
    """
    Векторизация словаря main_style.
    Признаки: размер, font_idx (хэш), цвет.
    :param main_style: dict с признаками основного стиля страницы.
    :return: numpy-вектор признаков.
    """
    size = float(main_style.get("size", 0.0))
    font = str(main_style.get("font", ""))
    color = float(main_style.get("color", 0))
    # font_idx = abs(hash(font)) % 10_000 if font else 0
    font_idx = int(hashlib.md5(font.encode()).hexdigest(), 16) % 10_000
    return np.array([
        size,
        font_idx,
        color
    ], dtype=np.float32)


def vectorize_given_area(given_area: List[float]) -> np.ndarray:
    """
    Векторизация bbox-области (например, границ страницы).
    :param given_area: Список из четырех координат [x0, y0, x1, y1].
    :return: numpy-вектор длины 4 (или padded, если длина меньше 4).
    """
    arr = np.array(given_area, dtype=np.float32)
    # Паддинг, если пришла нечетверка:
    if arr.size < 4:
        arr = np.pad(arr, (0, 4 - arr.size))
    return arr


def vectorize_block_spans(block_spans: List[Dict[str, Any]], keywords: Optional[List[str]] = None) -> np.ndarray:
    """
    Векторизация списка спанов одного блока.
    Стратегия: mean pooling + max pooling по всем признакам векторов спанов блока.
    Если список пуст — возвращается удвоенный dummy-вектор (всё нули).
    :param block_spans: список dict-спанов одного блока.
    :param keywords: (опционально) список ключевых слов для признаков.
    :return: numpy-вектор признаков.
    """
    if not block_spans:
        dummy = vectorize_span({}, keywords)
        return np.concatenate([dummy, dummy])
    arr = np.array([vectorize_span(span, keywords) for span in block_spans])
    mean_vec = arr.mean(axis=0)
    max_vec = arr.max(axis=0)
    return np.concatenate([mean_vec, max_vec])


def extend_samples(samples: List[Tuple[Dict[str, Any], Dict[str, Any], List[float], List[Dict[str, Any]]]]) -> \
        List[Tuple[Dict[str, Any], Dict[str, Any], List[float], List[Dict[str, Any]], np.ndarray]]:
    spans = [sample[0] for sample in samples]
    sorted_spans_by_page = group_and_sort_spans_by_page(spans)
    cached_page_features = cache_page_features(sorted_spans_by_page)
    extended_samples = []
    for sample in samples:
        span, main_style, given_area, block_spans = sample
        page_number = span["page_number"]
        extended_samples.append((span, main_style, given_area, block_spans, cached_page_features[page_number]))

    return extended_samples


def cache_page_features(sorted_spans_by_page: Dict[int, List[Dict[str, Any]]]) -> Dict[int, np.ndarray]:
    """
    Кэширует (вычисляет и сохраняет) агрегированные признаки для каждой страницы PDF.

    Принимает словарь, где ключ — номер страницы, а значение — список спанов этой страницы,
    и возвращает словарь, где ключ — номер страницы, а значение — numpy-вектор признаков,
    полученный функцией vectorize_page_features().

    Использование этого кэша позволяет быстро и удобно получать векторные признаки страницы
    для дальнейшего анализа или передачи в ML-модель без повторного пересчёта.

    :param sorted_spans_by_page: Словарь {page_number: [span1, ...]}, где каждый span — dict.
    :return: Словарь {page_number: numpy-вектор признаков страницы}.
    """
    return {
        page_number: vectorize_page_features(spans_on_page)
        for page_number, spans_on_page in sorted_spans_by_page.items()
    }


def vectorize_page_features(spans_on_page: List[Dict[str, Any]]) -> np.ndarray:
    """
    Векторизует список спанов одной страницы PDF в набор агрегированных признаков страницы.
    Может использоваться как глобальные признаки для анализа структуры страницы в модели.

    Агрегированные признаки:
        - Средний, максимальный, минимальный размер шрифта среди всех спанов страницы.
        - Количество уникальных шрифтов на странице.
        - Количество уникальных цветов на странице.
        - Средняя длина текста (в символах) среди всех спанов.
        - Количество уникальных блоков (block_index) на странице.
        - Общее количество спанов на странице.

    :param spans_on_page: Список спанов (dict), относящихся к одной странице.
    :return: numpy-вектор признаков страницы (dtype float32, shape (8,))
    """
    # Собираем размеры шрифта для всех спанов, где они есть
    sizes = [float(span.get("size", 0)) for span in spans_on_page if "size" in span]
    # Все используемые шрифты (имя)
    fonts = [span.get("font", "") for span in spans_on_page]
    # Все используемые цвета (обычно int)
    colors = [float(span.get("color", 0)) for span in spans_on_page if "color" in span]
    # Длины всех текстов в спанах (в символах)
    lengths = [len(span.get("text", "")) for span in spans_on_page]
    # Количество уникальных блоков на странице
    n_blocks = len(set(span.get("block_index", 0) for span in spans_on_page))
    # Общее количество спанов на странице
    n_spans = len(spans_on_page)

    return np.array([
        np.mean(sizes) if sizes else 0,         # Средний размер шрифта
        np.max(sizes) if sizes else 0,          # Максимальный размер шрифта
        np.min(sizes) if sizes else 0,          # Минимальный размер шрифта
        len(set(fonts)),                        # Количество уникальных шрифтов
        len(set(colors)),                       # Количество уникальных цветов
        np.mean(lengths) if lengths else 0,     # Средняя длина текста спана
        n_blocks,                               # Количество уникальных блоков
        n_spans                                 # Количество всех спанов
    ], dtype=np.float32)


def group_and_sort_spans_by_page(spans: List[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
    """
    Группирует спаны по номерам страниц и сортирует внутри каждой страницы
    по block_index, line_index и верхней координате bbox (если есть).
    Возвращает {page_number: [span1, span2, ...]}.

    :param spans: Список всех спанов (dict), каждый должен содержать page_number, block_index, line_index, bbox.
    :return: Словарь {page_number: [спаны на странице, отсортированные сверху вниз]}

    Пример вывода:
    {
        1: [spanA, spanB, ...],   # все спаны 1-й страницы, отсортированы сверху вниз
        2: [spanC, spanD, ...],
        # ...
    }
    """
    from collections import defaultdict

    pages: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for span in spans:
        page = span.get("page_number")
        pages[page].append(span)

    # Сортировка: сначала по block_index, затем line_index, затем bbox[1] (y0)
    for page, span_list in pages.items():
        span_list.sort(
            key=lambda s: (
                s.get("block_index", 0),
                s.get("line_index", 0),
                s.get("bbox", [0, 0, 0, 0])[1]
            )
        )
    return dict(pages)


# ======= Сохранение и загрузка =======
def save_dataset(features: List[np.ndarray], labels: List[int], path: str):
    """
    Сохраняет фичи (features) и метки (labels) в .npz файл для быстрого доступа/загрузки.
    :param features: Список numpy-векторов (обычно результат vectorize_sample_list).
    :param labels: Список int-меток (0/1).
    :param path: Путь к файлу .npz.
    """
    X = np.stack(features)  # превращаем список в матрицу
    y = np.array(labels, dtype=np.int32)
    np.savez_compressed(path, X=X, y=y)


def load_dataset(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Загружает фичи (X) и метки (y) из .npz файла, сохранённого с помощью save_dataset.
    :param path: путь к .npz-файлу.
    :return: tuple (X, y) — numpy-массивы.
    """
    data = np.load(path)
    X = data["X"]
    y = data["y"]
    return X, y

# ======= ПРИМЕР ИСПОЛЬЗОВАНИЯ =======
# my_sample = (span, main_style, given_area, block_spans)
# vector = vectorize_sample(my_sample)
