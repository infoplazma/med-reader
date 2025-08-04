"""
Нахождение блоков по тексту заголовка
"""
from typing import List, Dict, Any
import difflib


def find_blocks_by_title(graph: Dict[str, Any], title: str, exact: bool = True) -> List[Dict[str, Any]]:

    def collect_all_headings(nodes, level):
        result = []
        for node in nodes:
            if node.get("type") == "heading" and node.get("level") == level:
                result.append(node)
            result.extend(collect_all_headings(node.get("children", []), level))
        return result

    def match(node_text: str, query_text: str):
        if exact:
            return node_text.strip().lower() == query_text.strip().lower()
        else:
            ratio = difflib.SequenceMatcher(None, node_text.lower(), query_text.lower()).ratio()
            return ratio > 0.6  # configurable threshold

    # Шаг 1: определяем все уровни в графе
    all_levels = set()

    def gather_levels(nodes):
        for node in nodes:
            if node.get("type") == "heading":
                all_levels.add(node.get("level", 1))
                gather_levels(node.get("children", []))

    gather_levels(graph.get("knowledge", []))
    levels_sorted = sorted(all_levels)  # по возрастанию

    # Шаг 2: ищем по уровням
    for level in levels_sorted:
        matching = []
        candidates = collect_all_headings(graph["knowledge"], level)
        for node in candidates:
            if match(node.get("text", ""), title):
                matching.append(node)
        if matching:
            return matching  # возвращаем как только что-то нашли

    return []  # ничего не найдено


def transform_to_flatten_blocks(headings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    results = []

    def process_heading(node: Dict[str, Any]):
        current_heading = {
            "heading": node.get("text", ""),
            "level": node.get("level", 1),
            "text": ""
        }

        text_chunks = []
        heading_added = False  # <-- ключевой флаг

        for child in node.get("children", []):
            if child.get("type") == "text":
                text_chunks.append(child.get("text", ""))
            elif child.get("type") == "heading":
                if text_chunks and not heading_added:
                    current_heading["text"] = " ".join(text_chunks).strip()
                    results.append(current_heading)
                    heading_added = True

                process_heading(child)

                # После подзаголовка начинаем новый блок текста
                current_heading = {
                    "heading": node.get("text", ""),
                    "level": node.get("level", 1),
                    "text": ""
                }
                text_chunks = []
                heading_added = False

        if text_chunks and not heading_added:
            current_heading["text"] = " ".join(text_chunks).strip()
            results.append(current_heading)
        elif not text_chunks and not heading_added and not node.get("children"):
            # Пустой блок без children и текста
            results.append(current_heading)

    for h in headings:
        process_heading(h)

    return results


if __name__ == "__main__":
    import os
    from core.utils import load_json, create_local_logger, pretty_print_json

    GRAPHS_DIR = "../../tests/data/graphs"
    PDF_FILE = "Easy Paediatrics.pdf"
    PDF_FILE = "Guide-to-Common-Childhood-Infections-2023_Final-Approved.pdf"
    PDF_FILE = "Manual_of_childhood_infections.pdf"

    NODE_TEXT = "Mumps"

    print("Loading graph...")
    graph_path = os.path.join(GRAPHS_DIR, PDF_FILE.replace(".pdf", "_graph.json"))
    logger = create_local_logger()
    graph = load_json(graph_path, logger)

    matches = find_blocks_by_title(graph, NODE_TEXT)
    pretty_print_json(matches)
    print("="*180)

    flatten_blocks = transform_to_flatten_blocks(matches)
    pretty_print_json(flatten_blocks)
