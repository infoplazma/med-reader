"""
Для извлечения характеристик и стилей заголовков в ручную
"""
from copy import copy
from typing import Any, List, Dict, Tuple
import fitz  # PyMuPDF
import pymupdf

from block_parser.block_fun.headers_extractor import get_main_text_properties
from core.utils import int_to_hex_color


def define_heading_features(pdf_path: str | pymupdf.Document, target_headings: List[str], page_numbers: List[int] = None) -> List[Tuple[str, Dict[str, any]]]:
    """
    Поиск шрифта, размера и цвета для указанных заголовков на страницах.
    Возвращает список кортежей (заголовок, {font, size, color}).
    """
    if isinstance(pdf_path, str):
        doc = fitz.open(pdf_path)
    elif isinstance(pdf_path, pymupdf.Document):
        doc = copy(pdf_path)
    else:
        raise f"Недопустимый тип {type(pdf_path) = }"

    if page_numbers is None:
        page_numbers = list(range(1, doc.page_count + 1))

    found_headings: List[Tuple[str, Dict[str, any]]] = []
    target_set = set(h.strip().lower() for h in target_headings)

    for page_num in page_numbers:
        page_index = page_num
        if 0 <= page_index < doc.page_count:
            page = doc.load_page(page_index)
            text_dict = page.get_text("dict")

            for block in text_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        text = span.get("text", "").strip()
                        if text.lower() in target_set:
                            feature = {
                                "font": span.get("font"),
                                "size": span.get("size"),
                                "color": int_to_hex_color(span.get("color")),
                            }
                            found_headings.append((text, feature))
                            target_set.remove(text.lower())
                        if not target_set:
                            break

    doc.close()
    return found_headings


def find_all_headings(pdf_path: str | pymupdf.Document, page_numbers: List[int], headings_features: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Возвращает все span'ы, соответствующие заданным признакам заголовков (шрифт, размер, цвет).
    """
    if isinstance(pdf_path, str):
        doc = fitz.open(pdf_path)
    elif isinstance(pdf_path, pymupdf.Document):
        doc = copy(pdf_path)
    else:
        raise f"Недопустимый тип {type(pdf_path) = }"

    if page_numbers is None:
        page_numbers = list(range(1, doc.page_count + 1))

    matches = []

    for page_num in page_numbers:
        page_index = page_num - 1
        if 0 <= page_index < doc.page_count:
            page = doc.load_page(page_index)
            text_dict = page.get_text("dict")
            for block in text_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        text = span.get("text", "").strip()
                        if not text:
                            continue
                        color_hex = "#{:06x}".format(span["color"])
                        for feature in headings_features:
                            if (
                                span.get("font") == feature["font"]
                                and span.get("size") == feature["size"]
                                and color_hex == feature["color"]
                            ):
                                matches.append({
                                    "text": text,
                                    "font": span.get("font"),
                                    "size": span.get("size"),
                                    "color": color_hex,
                                    "page_number": page_num,
                                    "bbox": span.get("bbox")
                                })
                                break  # уже нашли совпадение, идем к следующему span'у

    doc.close()
    return matches


def find_different_headings(pdf_path: str | pymupdf.Document, page_numbers: List[int], headings_features: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Возвращает все span'ы, не соответствующие заданным признакам заголовков (шрифт, размер, цвет).
    """
    if isinstance(pdf_path, str):
        doc = fitz.open(pdf_path)
    elif isinstance(pdf_path, pymupdf.Document):
        doc = copy(pdf_path)
    else:
        raise f"Недопустимый тип {type(pdf_path) = }"

    if page_numbers is None:
        page_numbers = list(range(1, doc.page_count + 1))

    matches = []

    for page_num in page_numbers:
        page_index = page_num - 1
        if 0 <= page_index < doc.page_count:
            page = doc.load_page(page_index)
            text_dict = page.get_text("dict")
            for block in text_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        text = span.get("text", "").strip()
                        if not text:
                            continue
                        color_hex = "#{:06x}".format(span["color"])
                        for feature in headings_features:
                            if (
                                span.get("font") != feature["font"]
                                or span.get("size") != feature["size"]
                                or color_hex != feature["color"]
                            ):
                                matches.append({
                                    "text": text,
                                    "font": span.get("font"),
                                    "size": span.get("size"),
                                    "color": color_hex,
                                    "page_number": page_num,
                                    "bbox": span.get("bbox")
                                })
                                break  # уже нашли совпадение, идем к следующему span'у

    doc.close()
    return matches


def find_node_by_heading_text(graph: Dict[str, Any], heading_text: str) -> Dict[str, Any] | None:
    """
    Рекурсивно ищет первый узел-заголовок с заданным текстом.
    """
    def dfs(nodes):
        for node in nodes:
            if node.get("type") == "heading" and node.get("text") == heading_text:
                return node
            if "children" in node:
                result = dfs(node["children"])
                if result:
                    return result
        return None

    return dfs(graph.get("knowledge", []))


def get_descendants(node: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Рекурсивно извлекает всех потомков данного узла.
    """
    descendants = []

    def dfs(n):
        for child in n.get("children", []):
            descendants.append(child)
            if child.get("type") == "heading":
                dfs(child)

    dfs(node)
    return descendants


def extract_features(headings_features: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Извлекает только свойства без текста заголовка
    """
    return get_unique_dicts([x[1] for x in headings_features])


def get_unique_dicts(dict_list: List[Dict]) -> List[Dict]:
    """
    Возвращает из списка словарей только список с уникальными словарями
    """
    # Преобразуем словари в кортежи (ключ-значение), так как словари не хешируемы
    unique_tuples = {tuple(sorted(d.items())) for d in dict_list}
    # Преобразуем кортежи обратно в словари
    return [dict(t) for t in unique_tuples]


if __name__ == "__main__":
    import os
    from core.utils import create_local_logger, custom_print
    from block_parser.block_fun.pdf_span_parser import get_all_spans

    DIR = "../../data/books/en_ext"
    PDF_FILE = "Easy Paediatrics.pdf"
    JSON_GRAPH_PATH = "../../tests/data/knowledge_graph.json"

    HEADINGS = ["Neonatal Problems in Term Babies", "RESPIRATORY DISORDERS",
                "Differentiating jitteriness from seizures",
                "Clinical features",
                "Predisposing factors",
                "NEONATAL CONVULSIONS AND JITTERINESS",
                "Neonatal jitteriness"]

    HEADING_TEXT = "RESPIRATORY DISORDERS"

    logger = create_local_logger()
    pdf_path = os.path.join(DIR, PDF_FILE)
    PAGES = [81]

    doc = fitz.open(pdf_path)

    # Определить свойства заголовков
    headings_features = define_heading_features(doc, HEADINGS, PAGES)
    custom_print("headings_features:", headings_features, width=180)
    headings_features = get_unique_dicts([x[1] for x in headings_features])
    custom_print("headings_features:", headings_features, width=180)
    matches = find_all_headings(doc, PAGES, headings_features)
    print("="*180)
    custom_print("All headings:", matches, width=180)

    print("=" * 180)
    pages_spans = get_all_spans(doc, PAGES)
    main_text_props = get_main_text_properties(pages_spans)
    print("\n", f"{main_text_props = }")
    matches = find_different_headings(doc, PAGES, [main_text_props])
    custom_print("All headings:", matches, width=180)


    # # Определить граф знаний
    # graph = load_json(JSON_GRAPH_PATH, logger)
    #
    # if graph:
    #
    #     node = find_node_by_heading_text(graph, HEADING_TEXT)
    #
    #     if node:
    #         descendants = get_descendants(node)
    #         for d in descendants:
    #             print(f"{d['type']}: {d['text']}")
    #     else:
    #         print(f"Заголовок '{HEADING_TEXT}' не найден")
    # else:
    #     print(f"Graph не найден")
