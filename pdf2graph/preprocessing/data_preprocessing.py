"""
Подготовка списка спанов для последующей векторизации
Формат данных:
    samples = [(span, main_style, given_area, block_spans), ...]
    labels = [int, ...]
"""
import os
from typing import Tuple, List, Dict, Any, Optional, Literal
from collections import defaultdict

from core.utils import custom_print, save_json
from pdf2graph.preprocessing.span_parser import extract_spans
from pdf2graph.utils import get_style, get_main_text_properties


def preprocess_data(
        input_examples: Dict[str, Any],
        marking_flag: str,
        marking_type: Literal['custom', 'structure'] = 'custom',
        field_name: Literal['samples', 'footer', 'contents'] = "samples",  # 'samples', 'footer' это 'custom'
        spans_path: str = None,
        mark_largest_only: bool = True
) -> Tuple[List[Tuple], List[int]]:
    """
    Универсальная функция подготовки данных для последующей векторизации и обучения.
    Позволяет разметить любые структуры (footer, contents, table, header, etc).
    :param input_examples: структура с описанием источников и примеров
    :param marking_flag: строка-флаг для разметки (например, 'is_footer', 'is_contents', ...)
    :param marking_type: режим разметки ('custom' или 'structure')
    :param field_name: имя поля в структуре input_examples которое содержит необходимые примеры.
    :param spans_path:
        Необязательный путь к json-файлу.
        Если некоторые из указанных в samples текстов не найдены среди спанов страницы,
        то все спаны этих страниц будут сохранены по этому пути для последующего анализа.
    :param mark_largest_only: Если True (по умолчанию), маркируется только спан с максимальным размером.
                             Если False — маркируются все совпадающие спаны.
    :return: (gp_args, gp_labels) для дальнейшего обучения/инференса
    """

    # --- Валидация структуры данных ---
    validate_input_examples(input_examples, marking_type, field_name)

    gp_args, gp_labels = [], []
    page_num_offset = 0
    src_dir = input_examples['src_dir']
    for source in input_examples["sources"]:
        pdf_path = source["pdf_path"]
        print(f"pdf source: \"{pdf_path}\"...")
        pdf_path = os.path.join(src_dir, pdf_path)

        if marking_type == 'custom':
            # --- Для custom: переносим номера страниц
            page_map = {old: i + page_num_offset for i, old in enumerate(source[field_name].keys(), start=1)}
            trans_page_map = dict(zip(page_map.values(), page_map.keys()))
            page_numbers = list(source[field_name].keys())
            samples = {page_map[k]: v for k, v in source[field_name].items()}
            print(f"Обрабатываемые страницы с примерами {page_numbers = }")
            print(f"{page_map = }")
            print(f"{trans_page_map = }")
            spans = extract_spans(pdf_path, page_numbers=page_numbers)
            for span in spans:
                span["page_number"] = page_map[span["page_number"]]
                span["source"] = pdf_path
            page_num_offset += len(source[field_name])
        elif marking_type == "structure":
            # --- Для structure: не меняем номера страниц
            samples = source[field_name]
            # Собираем все страницы из start, end, header, negative_examples
            page_numbers = []
            if "samples" in source:
                page_numbers = list(source["samples"].keys())
            start, end = int(next(iter(samples['start']))), int(next(iter(samples['end'])))
            page_numbers += list(range(start, end + 1))
            if 'negative_examples' in samples:
                page_numbers += [int(pn) for pn in samples['negative_examples']]
            page_numbers = list(set(page_numbers))
            print(f"Обрабатываемые страницы с примерами {page_numbers = }")
            spans = extract_spans(pdf_path, page_numbers=page_numbers)
            for span in spans:
                span["source"] = pdf_path  # page_number не меняем!
        else:
            raise ValueError(f"Неверное значение marking_type: {marking_type}, допустимо 'custom', 'structure'")

        all_spans = extract_spans(pdf_path)
        main_style = get_main_text_properties(all_spans)
        custom_print("main_style", main_style)

        # --- Маркировка ---
        if marking_type == 'custom':
            mr_spans = mark_custom_spans(spans, samples, marking_flag, spans_path, trans_page_map, mark_largest_only)
        elif marking_type == 'structure':
            mr_spans = mark_structure_spans(spans, samples, marking_flag, spans_path)
        else:
            raise ValueError(f"Неверное значение marking_type: {marking_type}, допустимо 'custom', 'structure'")

        page_areas = compute_page_areas(mr_spans)
        custom_print("page_areas", page_areas)

        # Ключевое изменение: используем marking_flag для генерации меток
        args, labels = prepare_gp_args(mr_spans, page_areas, main_style, marking_flag)
        gp_args.extend(args)
        gp_labels.extend(labels)
    return gp_args, gp_labels


def mark_custom_spans(
    spans: List[Dict[str, Any]],
    samples: Dict[int, List[str]],
    marking_flag: Optional[str] = "is_custom",
    spans_path: Optional[str] = None,
    page_map: Optional[Dict[int, int]] = None,
    mark_largest_only: bool = True
) -> List[Dict[str, Any]]:
    """
    Маркирует спаны, соответствующие пользовательским правилам (например, футеры, заголовки, таблицы и т.д.),
    по предоставленному списку текстов для каждой страницы.

    Специальное поведение: если на странице несколько спанов с одним и тем же целевым текстом,
    маркируется либо только спан с максимальным размером ('size') (по умолчанию),
    либо все совпадающие спаны (если mark_largest_only=False).

    :param spans: Список всех спанов документа (dict с ключами "text", "page_number", ...).
    :param samples: Словарь вида {page_number: [target_text1, target_text2, ...]}.
    :param marking_flag: Ключ для разметки спанов (например, "is_footer", "is_header").
    :param spans_path: Необязательный путь к json-файлу для анализа не найденных текстов.
    :param page_map: Необязательный словарь отображения номеров страниц.
    :param mark_largest_only: Если True (по умолчанию), маркируется только спан с максимальным размером.
                             Если False — маркируются все совпадающие спаны.
    :return: Новый список спанов с выставленным marking_flag: True/False.
    :raises ValueError: Если хотя бы один из целевых текстов не найден на странице.
    """
    marked_spans = []
    sorted_spans = [dict(span) for span in spans if span["page_number"] in samples]
    pages_with_problems = {}

    for page_number, texts in samples.items():
        found_texts = []
        page_spans = [span for span in sorted_spans if span["page_number"] == page_number]
        for text in texts:
            candidates = [span for span in page_spans if span["text"] == text]
            if not candidates:
                continue  # Не найден ни один спан с этим текстом (обработка далее)
            if mark_largest_only:
                # Только самый большой по размеру
                best_span = max(candidates, key=lambda s: float(s.get("size", 0)))
                best_span[marking_flag] = True
                found_texts.append(text)
                # Остальные — False
                for span in candidates:
                    if span is not best_span:
                        span[marking_flag] = False
            else:
                # Все подходящие — True
                for span in candidates:
                    span[marking_flag] = True
                found_texts.append(text)
        # Остальные спаны на странице явно False (если ещё не размечены)
        for span in page_spans:
            if marking_flag not in span:
                span[marking_flag] = False
            marked_spans.append(span)
        # Проверка отсутствия всех target_text
        if len(set(found_texts)) != len(set(texts)):
            if spans_path is not None:
                pages_with_problems[page_number] = page_spans
                print(f"\nНе обнаружены некоторые спаны на страницах! Спаны с этих страниц будут сохранены!")
                save_json(pages_with_problems, spans_path)
            if page_map:
                print(f"{page_map = }")
            not_found = [t for t in texts if t not in found_texts]
            raise ValueError(f"На странице '{page_number}' не найден(ы) текст(ы): '{not_found}'")
    return marked_spans


def mark_structure_spans(
        spans: List[Dict[str, Any]],
        samples: Dict[str, Any],
        marking_flag: Optional[str] = "is_structure",
        spans_path: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Универсальная автоматическая разметка структур (например, contents, table, figures и др.)
    по правилам "от-до" с возможностью маркировки заголовка и негативных примеров.

    :param spans:
        Список всех спанов документа (dict с ключами "text", "page_number", ...).
    :param samples:
        Словарь с ключами:
            - 'start': {page_number: [texts]} — страница и список текстов, где начинается структура.
            - 'end': {page_number: [texts]} — страница и список текстов, где структура заканчивается.
            - 'header': {page_number: [texts]} — (опционально) страница и тексты заголовка структуры.
            - 'negative_examples': [page_number, ...] — (опционально) список страниц,
                на которых спаны явно НЕ относятся к структуре.
    :param marking_flag:
        Ключ (строка) для разметки основной структуры (например, "is_contents", "is_table", "is_figure").
        В каждый спан будет добавлен ключ с этим именем, принимающий значение True или False.
    :param spans_path:
        Необязательный путь к json-файлу. Если не удалось найти начальный или конечный спан для структуры,
        то будут сохранены спаны всех соответствующих страниц для ручного анализа.
    :return:
        Новый список спанов с выставленными флагами:
            - marking_flag (True/False) для основной структуры,
            - "is_header" (True) для спанов, совпадающих с заголовком (если он задан).
    :raises ValueError:
        Если не удалось найти начальный или конечный спан для структуры
        (т.е. не найден текст ни в одном спане на указанной странице).
    """
    # --- Парсинг опорных точек ---
    start_page, start_texts = list(samples['start'].items())[0]
    end_page, end_texts = list(samples['end'].items())[0]
    neg_pages = set(samples.get('negative_examples', []))

    start_page = int(start_page)
    end_page = int(end_page)

    # --- Header (опционально) ---
    header_page, header_texts = None, None
    if 'header' in samples:
        header_page, header_texts = list(samples['header'].items())[0]
        header_page = int(header_page)

    # --- Поиск индексов ---
    def find_first_span(page, texts):
        for i, span in enumerate(spans):
            if span['page_number'] == page and span.get('text', '').strip() in texts:
                return i
        return None

    def find_last_span(page, texts):
        for i in range(len(spans) - 1, -1, -1):
            span = spans[i]
            if span['page_number'] == page and span.get('text', '').strip() in texts:
                return i
        return None

    start_idx = find_first_span(start_page, start_texts)
    end_idx = find_last_span(end_page, end_texts)

    if start_idx is None or end_idx is None:
        if spans_path is not None:
            # Формируем структуру только с теми страницами, где проблема
            search_pages = {}
            if start_idx is None:
                # start_page — где должен быть стартовый текст
                search_pages[start_page] = start_texts
            if end_idx is None:
                # end_page — где должен быть конечный текст
                search_pages[end_page] = end_texts
            print(f"\nНе обнаружены некоторые спаны на страницах ! Спаны с этих страниц будут сохранены !")
            save_spans_with_missing_texts(spans, search_pages, spans_path)
        if start_idx is None:
            raise ValueError(f"Не найдены начальный спан для структуры! {start_texts}")
        if end_idx is None:
            raise ValueError(f"Не найдены конечный спан для структуры! {end_texts}")

    # --- Header индексы (опционально) ---
    header_idxs = set()
    if header_page is not None and header_texts is not None:
        for i, span in enumerate(spans):
            if span['page_number'] == header_page and span.get('text', '').strip() in header_texts:
                header_idxs.add(i)

    # --- Маркировка ---
    marked_spans = []
    for idx, span in enumerate(spans):
        page_num = span["page_number"]

        # 1. Header — добавляем is_header, но не сбрасываем основной флаг!
        if idx in header_idxs:
            span["is_header"] = True

        # 2. Негативные примеры
        if page_num in neg_pages:
            span[marking_flag] = False
        # 3. Основная структура
        elif start_idx <= idx <= end_idx:
            span[marking_flag] = True
        else:
            span[marking_flag] = False

        marked_spans.append(span)
    return marked_spans


def compute_page_areas(spans: List[Dict[str, Any]]) -> Dict[int, Tuple[float, float, float, float]]:
    """
    Для каждой страницы вычисляет минимальный ограничивающий прямоугольник по всем спанам.
    :param spans: список всех спанов документа
    :return: словарь {page_number: (x0, y0, x1, y1)}
    """
    page_boxes = defaultdict(list)
    for span in spans:
        page_boxes[span["page_number"]].append(span["bbox"])

    page_areas = {}
    for page, bboxes in page_boxes.items():
        x0 = min(b[0] for b in bboxes)
        y0 = min(b[1] for b in bboxes)
        x1 = max(b[2] for b in bboxes)
        y1 = max(b[3] for b in bboxes)
        page_areas[page] = (x0, y0, x1, y1)
    return page_areas


def prepare_gp_args(
        spans: List[Dict[str, Any]],
        page_areas: Dict[int, Tuple[float, float, float, float]],
        main_style: Dict[str, Any],
        marking_flag: str
) -> Tuple[List[Tuple], List[int]]:
    """
    Формирует список аргументов для GP и список меток (is_footer) для всех спанов.
    :param spans: список всех спанов (уже размеченных как footer/not)
    :param page_areas: {page_number: (x0, y0, x1, y1)}
    :param main_style: словарь основного стиля страницы/документа
    :return: (args_list, labels)
    """
    # Группируем спаны по страницам
    pages = defaultdict(list)
    for span in spans:
        page_num = span["page_number"]
        pages[page_num].append(span)

    args_list = []
    labels = []

    for page_num, page_spans in pages.items():
        # Группируем по block_index только в рамках одной страницы
        block_map = defaultdict(list)
        for span in page_spans:
            idx = span["block_index"]
            block_map[idx].append(span)

        given_area = tuple(page_areas[page_num])

        for span in page_spans:
            block_spans = block_map[span["block_index"]]
            # Формируем аргументы как (span, main_style, given_area, block_spans)
            args = (
                span,  # dict: полный объект спана
                main_style,  # dict: основной стиль
                given_area,  # tuple: (x0, y0, x1, y1)
                block_spans  # list[dict]: все спаны этого блока
            )
            args_list.append(args)
            # Используем 1/0, по умолчанию неразмеченные считаем не футером
            labels.append(int(span.get(marking_flag, False)))
    return args_list, labels


def validate_input_examples(
        input_examples: Dict[str, Any],
        marking_type: Literal['custom', 'structure'],
        field_name: Literal['samples', 'footer', 'contents']
) -> None:
    """
    Проверяет структуру input_examples для разных режимов разметки.
    """
    if not isinstance(input_examples, dict):
        raise ValueError("input_examples должен быть словарём.")
    if "src_dir" not in input_examples or "sources" not in input_examples:
        raise ValueError("input_examples должен содержать ключи 'src_dir' и 'sources'.")
    sources = input_examples["sources"]
    if not isinstance(sources, list) or len(sources) == 0:
        raise ValueError("'sources' должен быть непустым списком.")
    for src in sources:
        if "pdf_path" not in src or field_name not in src:
            raise ValueError(f"В каждом source должен быть 'pdf_path' и '{field_name}'.")
        samples = src[field_name]
        if marking_type == "custom":
            for k, v in samples.items():
                if not isinstance(v, list):
                    raise ValueError(f"В custom-структуре все значения samples должны быть списками (ошибка на странице {k}).")
        elif marking_type == "structure":
            # 'start' и 'end' обязательны, остальные — опциональны
            for point in ['start', 'end']:
                if point not in samples:
                    raise ValueError(f"В structure-структуре должен быть ключ '{point}'.")
                val = samples[point]
                if not isinstance(val, dict) or len(val) != 1:
                    raise ValueError(f"'{point}' должен быть словарём с одной парой {point}_page: [texts]")
                for pg, texts in val.items():
                    if not isinstance(texts, list):
                        raise ValueError(f"В '{point}' значение должно быть списком текстов (страница {pg}).")
            if "header" in samples:
                header = samples["header"]
                if not isinstance(header, dict) or len(header) != 1:
                    raise ValueError("'header' должен быть словарём с одной парой страница: [тексты].")
            if "negative_examples" in samples:
                neg = samples["negative_examples"]
                if not isinstance(neg, list):
                    raise ValueError("'negative_examples' должен быть списком страниц.")


def find_not_marked_span(
    spans: List[Dict[str, Any]],
    marking_flag: str = "is_footer"
) -> Dict[int, List[Dict[str, Any]]]:
    """
    Находит неразмеченные спаны, совпадающие по стилю с размеченными,
    и группирует их по страницам (отсортированным по номеру).

    :param spans: Список всех спанов (dict).
    :param marking_flag: Ключ-флаг для разметки (например, "is_footer", "is_contents").
    :return: Словарь {page_number: [спаны]}, только для неразмеченных спанов.
    """
    # Собираем стили всех размеченных спанов
    marked_styles = set()
    for span in spans:
        if span.get(marking_flag, False):
            style_tuple = tuple(sorted(get_style(span).items()))
            marked_styles.add(style_tuple)

    # Группируем неразмеченные спаны по страницам
    grouped = defaultdict(list)
    for span in spans:
        style_tuple = tuple(sorted(get_style(span).items()))
        if style_tuple in marked_styles and not span.get(marking_flag, False):
            page_num = int(span.get("page_number", -1))
            grouped[page_num].append(span)

    # Возвращаем отсортированный словарь
    return dict(sorted(grouped.items()))


def save_spans_with_missing_texts(
    spans: List[Dict[str, Any]],
    search_pages: Dict[int, List[str]],
    out_path: str
) -> None:
    """
    Сохраняет в JSON только те страницы (list of spans), на которых не найден ни один текст из search_pages.
    :param spans: Все спаны.
    :param search_pages: {page_number: [text1, text2, ...]} - тексты, которые нужно найти на странице.
    :param out_path: Куда сохранять результат.
    """
    pages_with_missing_texts = {}
    for page_num, texts in search_pages.items():
        page_spans = [span for span in spans if span['page_number'] == page_num]
        found = any(
            span.get('text', '').strip() in set(texts)
            for span in page_spans
        )
        if not found:
            pages_with_missing_texts[page_num] = page_spans

    if pages_with_missing_texts:
        save_json(pages_with_missing_texts, out_path)


# ==== Пример использования ====
# if __name__ == "__main__":
#     """
#     Создаем список из образцов (span, main_style, given_area, block_spans) для последующей векторизации
#     """
#     from pdf2graph.examples.footer_examples import FOOTER_EXAMPLES
#     from pdf2graph.examples.contents_examples import CONTENTS_EXAMPLES
#
#     KEYS = ["footer", "contents", "all"]
#     KEY = "contents"
#
#     # --- ПУТИ К ПАПКАМ И ФАЙЛАМ ---
#     DATA_DIR = "../data"
#     SPANS_PATH: str = os.path.join(DATA_DIR, "spans.json")
#     FOOTER_SAMPLES_PATH: str = os.path.join(DATA_DIR, "footer_samples.json")
#     FOOTER_LABELS_PATH: str = os.path.join(DATA_DIR, "footer_labels.json")
#     CONTENTS_SAMPLES_PATH: str = os.path.join(DATA_DIR, "contents_samples.json")
#     CONTENTS_LABELS_PATH: str = os.path.join(DATA_DIR, "contents_labels.json")
#
#     if KEY in ["footer", "all"]:
#         # --- ПОДГОТОВКА ОБУЧАЮЩИХ ДАННЫХ ДЛЯ ФУТЕРА ---
#         samples, labels = preprocess_data(FOOTER_EXAMPLES, 'is_footer')
#         save_json(samples, FOOTER_SAMPLES_PATH)
#         save_json(labels, FOOTER_LABELS_PATH)
#
#         print(f"Подготовлено {len(samples)} примеров для GP. Пример первого аргумента:")
#         pretty_print_json(samples[0])  # печатаем только сам спан (dict)
#         print("Первая метка (footer?):", labels[0])
#
#     if KEY in ["contents", "all"]:
#         # --- ПОДГОТОВКА ОБУЧАЮЩИХ ДАННЫХ ДЛЯ СОДЕРЖАНИЯ ---
#         samples, labels = preprocess_data(CONTENTS_EXAMPLES, 'is_contents', marking_type='structure', spans_path=SPANS_PATH)
#         save_json(samples, CONTENTS_SAMPLES_PATH)
#         save_json(labels, CONTENTS_LABELS_PATH)

