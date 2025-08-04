from collections import Counter
import re
from typing import Any, Dict, List, Tuple


def normalize_text(text: str) -> str:
    """Нормализует текст для сравнения: удаляет лишние пробелы и приводит к нижнему регистру."""
    return re.sub(r'\s+', ' ', text.strip()).lower()


def get_main_text_properties(json_data: dict) -> Dict[str, any]:
    """
    Определяет размер шрифта и цвет основного текста на основе частоты их появления.
    Возвращает словарь с наиболее частыми размером шрифта и цветом.
    """
    font_sizes = []
    colors = []

    # Собираем все размеры шрифта и цвета из спанов
    for page in json_data.get("pages", []):
        for block in page.get("blocks", []):
            for line in block["lines"]:
                for span in line["spans"]:
                    font_sizes.append(span["size"])
                    colors.append(span["color"])

    # Подсчитываем частоту
    size_counter = Counter(font_sizes)
    color_counter = Counter(colors)

    # Определяем наиболее частые значения
    main_font_size = size_counter.most_common(1)[0][0] if size_counter else 10.0
    main_color = color_counter.most_common(1)[0][0] if color_counter else "#231f20"

    return {
        "main_font_size": main_font_size,
        "main_color": main_color
    }


def get_heading_frequency(json_data: Dict[str, List[Dict]], min_occurrences: int = 2) -> Tuple[
    Dict[str, Dict[str, any]], List[Dict[str, any]]]:
    """
    Подсчитывает частоту появления текста заголовков из результата identify_headers и определяет потенциальные заголовки.
    Включает информацию о размерах шрифта для каждого заголовка.

    Args:
        json_data: Результат функции identify_headers, содержащий список заголовков (спанов).
        min_occurrences: Минимальное количество появлений для включения в список потенциальных заголовков.

    Returns:
        Кортеж (text_counts, potential_headers):
        - text_counts: Словарь с нормализованным текстом заголовков, где значение — словарь с полями:
          - count: Количество появлений.
          - sizes: Список уникальных размеров шрифта.
        - potential_headers: Список словарей, каждый из которых содержит:
          - text: Оригинальный текст заголовка.
          - sizes: Список уникальных размеров шрифта.
          Для заголовков, встречающихся чаще min_occurrences.
    """
    text_counts = {}
    original_texts = {}  # Для хранения нормализованного текста -> оригинального текста

    # Собираем текст и размеры заголовков из результата identify_headers
    for header in json_data.get("headers", []):
        text = header["text"]
        normalized_text = normalize_text(text)
        size = header["size"]  # Размер шрифта из спана

        # Обновляем text_counts
        if normalized_text in text_counts:
            text_counts[normalized_text]["count"] += 1
            if size not in text_counts[normalized_text]["sizes"]:
                text_counts[normalized_text]["sizes"].append(size)
        else:
            text_counts[normalized_text] = {
                "count": 1,
                "sizes": [size]
            }

        # Сохраняем последний оригинальный текст для нормализованного ключа
        original_texts[normalized_text] = text

    # Определяем потенциальные заголовки (текст, встречающийся чаще min_occurrences)
    potential_headers = [
        {"text": original_texts[text], "sizes": data["sizes"]}
        for text, data in text_counts.items()
        if data["count"] >= min_occurrences
    ]

    return text_counts, potential_headers


def is_bold_font(font: str) -> bool:
    """Проверяет, является ли шрифт жирным или тяжелым."""
    bold_indicators = ['medium', 'heavy', 'bold']
    return any(indicator in font.lower() for indicator in bold_indicators)


def identify_headers(json_data: Dict, heading_features: List[Dict[str, any]]) -> Dict[str, List[Dict]]:
    """
    Идентифицирует заголовки в JSON-данных, фильтруя блоки по комбинациям шрифта, размера и цвета.

    Args:
        json_data: JSON-ответ от structure_text, содержащий страницы, блоки, строки и спаны.
        heading_features: Список словарей с комбинациями характеристик заголовков, например:
            [
                {"font": "AvenirLTStd-Medium", "size": 14.0, "color": "#24408f"},
                {"font": "AvenirLTStd-Light", "size": 12.0, "color": "#d2232a"}
            ]

    Returns:
        Словарь с ключом "headers", содержащим список заголовков. Каждый заголовок включает:
        - page_number: Номер страницы.
        - text: Текст заголовка, сформированный из соответствующих спанов.
        - matching_spans: Список спанов, соответствующих критериям.
    """
    pages = json_data.get("pages", [])

    # Проверяем, что heading_features не пуст
    if not heading_features:
        return {"headers": []}

    matching_spans = []
    for page in pages:
        page_number = page["page_number"]
        for block in page["blocks"]:
            # Проверяем каждый спан в блоке
            for line in block["lines"]:
                for span in line["spans"]:
                    span_font = span["font"]
                    span_size = span["size"]
                    span_color = span["color"]

                    # Проверяем, соответствует ли спан хотя бы одной комбинации
                    for feature in heading_features:

                        if (span_font == feature["font"] and
                                span_size == feature["size"] and
                                span_color == feature["color"]):

                            matching_spans.append({
                                "text": span["text"],
                                "font": span_font,
                                "size": span_size,
                                "color": span_color,
                                "bbox": span["bbox"],
                                "page_number": page_number
                            })
                            break

    return {"headers": matching_spans}


def build_knowledge_graph(json_data: Dict[str, Any], headers: Dict[str, List[Dict[str, Any]]]) -> Dict[str, List[Dict[str, Any]]]:
    """
    Строит древовидный граф знаний на уровне спанов.
    - Спаны упорядочиваются по координатам (сверху вниз, затем слева направо).
    - Заголовки (span-элементы, найденные в headers['headers']) создают новые узлы.
    - Обычные спаны группируются в текстовые узлы под ближайшим заголовком.
    - Вложенность определяется размером шрифта: больший размер = более высокий уровень.

    :param json_data: выход structure_text
    :param headers: выход identify_headers
    :return: дерево знаний в формате {'knowledge_graph': [...]}.
    """
    # Подготовка: множество ключей заголовков по (page, bbox)
    header_keys = set(
        (h['page_number'], tuple(h['bbox']))
        for h in headers.get('headers', [])
    )
    # Уникальные размеры заголовков, сортируем по убыванию
    header_sizes = sorted({h['size'] for h in headers.get('headers', [])}, reverse=True)

    knowledge_graph: List[Dict[str, Any]] = []

    # Вспомогательная функция создания узла
    def make_node(node_type: str, text: str, span: Dict[str, Any], page_num: int) -> Dict[str, Any]:
        node: Dict[str, Any] = {
            'type': node_type,
            'text': text,
            'page_number': page_num,
            'bbox': span.get('bbox'),
            'children': []
        }
        if node_type == 'heading':
            node.update({
                'size': span.get('size'),
                'font': span.get('font'),
                'color': span.get('color')
            })
        return node

    # Обрабатываем страницы по очереди
    for page in json_data.get('pages', []):
        page_num = page.get('page_number')
        # Собираем все спаны страницы
        spans: List[Dict[str, Any]] = []
        for block in page.get('blocks', []):
            for line in block.get('lines', []):
                spans.extend(line.get('spans', []))

        # Сортировка: сначала по y, затем по x
        spans.sort(key=lambda s: (s['bbox'][1], s['bbox'][0]))

        # Стек активных заголовков
        header_stack: List[Dict[str, Any]] = []

        for span in spans:
            key = (page_num, tuple(span.get('bbox', [])))
            if key in header_keys:
                # Заголовок найден
                node = make_node('heading', span.get('text', ''), span, page_num)
                # Очистка стека до узлов с большим размером шрифта
                while header_stack and header_stack[-1]['size'] <= node['size']:
                    header_stack.pop()
                if header_stack:
                    header_stack[-1]['children'].append(node)
                else:
                    knowledge_graph.append(node)
                header_stack.append(node)
            else:
                # Обычный текстовый спан
                text = span.get('text', '')
                if not header_stack:
                    # Нет ни одного заголовка -> добавляем в корень
                    knowledge_graph.append(make_node('text', text, span, page_num))
                else:
                    parent = header_stack[-1]
                    # Если последний ребёнок текстовый узел, объединяем текст
                    if parent['children'] and parent['children'][-1]['type'] == 'text':
                        parent['children'][-1]['text'] += ' ' + text
                    else:
                        parent['children'].append(make_node('text', text, span, page_num))

    return {'knowledge_graph': knowledge_graph}


# Пример использования:
if __name__ == "__main__":
    from pprint import pprint
    from core.utils import create_local_logger, save_json, load_json, custom_print

    JSON_SOURCE_PATH = "../../tests/data/output.json"
    JSON_HEADING_PATH = "../../tests/data/headings.json"
    JSON_GRAPH_PATH = "../../tests/data/knowledge_graph.json"

    HEADING_FEATURES = [
        {"font": "AvenirLTStd-Medium", "size": 14.0, "color": "#24408f"},  # Для "Neonatal Problems in Term Babies"
        {"font": "AvenirLTStd-Light", "size": 12.0, "color": "#d2232a"},  # Для "RESPIRATORY DISORDERS"
        {"font": "AvenirLTStd-Light", "size": 12.0, "color": "#24408f"},  # Для "Meconium aspiration syndrome"
        {"font": "AvenirLTStd-LightOblique", "size": 10.0, "color": "#d2232a"},  # Для "Clinical features", "Management", "Predisposing factors"
        {"font": "Avenir-LightOblique", "size": 10.0, "color": "#d2232a"},  # Investigations
        {"font": "AvenirLTStd-Heavy", "size": 10.0, "color": "#231f20"},
    ]

    logger = create_local_logger()
    json_data = load_json(JSON_SOURCE_PATH, logger)  # JSON-ответ от structure_text

    main_properties = get_main_text_properties(json_data)
    print("Основные свойства текста:", main_properties)
    heading_result = identify_headers(json_data, HEADING_FEATURES)
    custom_print("Идентифицированные заголовки:", heading_result, width=180)
    save_json(heading_result, JSON_HEADING_PATH, logger)
    heading_frequency, _ = get_heading_frequency(heading_result)
    custom_print("\nЧастота разделов:", heading_frequency)
    knowledge_graph = build_knowledge_graph(json_data, heading_result)
    save_json(knowledge_graph, JSON_GRAPH_PATH, logger)
