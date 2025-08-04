from typing import Any, Dict, List
from core.utils import approx_equal


REL_TOL = 0.005


def build_global_knowledge_graph(source: str, spans: List[Dict[str, Any]], heading_styles: List[Dict[str, Any]]) -> Dict[str, Any]:
    heading_styles_sorted = sorted(heading_styles, key=lambda x: -x["size"])
    style_to_level = {
        (h["font"], round(h["size"], 2), h["color"]): idx + 1
        for idx, h in enumerate(heading_styles_sorted)
    }

    def get_level(span):
        style_key = (span["font"], round(span["size"], 2), span["color"])
        return style_to_level.get(style_key)

    def is_same_block(ref_span: dict, candidate_span: dict, x0_threshold: float = 30.0) -> bool:
        """
        Проверяет, можно ли отнести candidate_span к блоку ref_span.
        Сравнивает начальные x-координаты (bbox[0]).
        Позволяет логическим блокам продолжаться на следующей странице.
        """
        x0_ref = ref_span["bbox"][0]
        x0_candidate = candidate_span["bbox"][0]

        return abs(x0_ref - x0_candidate) <= x0_threshold

    graph = {"source": source, "knowledge": []}
    stack = []
    last_heading_span = None

    first_span = spans[0]
    spans_copy = list(spans)
    if get_level(first_span) != 1:
        # Add default heading node
        default_style = heading_styles_sorted[0]
        default_span = {
            "text": "Untitled Section",
            "page_number": first_span.get("page_number", 1),
            "font": default_style["font"],
            "size": default_style["size"],
            "color": default_style["color"],
            "bbox": first_span["bbox"]
        }
        spans_copy = [default_span] + spans_copy

    for span in spans_copy:
        text = span["text"].strip()
        if not text:
            continue

        font = span["font"]
        size = round(span["size"], 2)
        color = span["color"]
        bgcolor = span.get("background_color", "#ffffff")
        page_number = span.get("page_number")
        style = {
            "font": font,
            "size": size,
            "color": color,
            "background_color": bgcolor
        }

        level = get_level(span)

        if level:  # Заголовок
            node = {
                "type": "heading",
                "level": level,
                "text": text,
                "page_number": page_number,
                "style": style,
                "children": []
            }

            while stack and stack[-1]["level"] >= level:
                stack.pop()

            if stack:
                stack[-1]["children"].append(node)
            else:
                graph["knowledge"].append(node)

            stack.append(node)
            last_heading_span = span  # запоминаем для проверки блока

        else:  # Обычный текст
            if stack and last_heading_span:  #  and is_same_block(last_heading_span, span)
                stack[-1]["children"].append({
                    "type": "text",
                    "style": style,
                    "text": text
                })
            else:
                # Текст вне блоков — добавляем как note
                graph["knowledge"].append({
                    "type": "note",
                    "page_number": page_number,
                    "style": style,
                    "text": text
                })

    return graph


# def build_global_knowledge_graph(spans: List[Dict[str, Any]], heading_styles: List[Dict[str, Any]]) -> Dict[str, Any]:
#     heading_styles_sorted = sorted(heading_styles, key=lambda x: -x["size"])
#     style_to_level = {
#         (h["font"], round(h["size"], 2), h["color"]): idx + 1
#         for idx, h in enumerate(heading_styles_sorted)
#     }
#
#     custom_print("style_to_level:", style_to_level, width=180)
#
#     def get_level(span):
#         style_key = (span["font"], round(span["size"], 2), span["color"])
#         return style_to_level.get(style_key)
#
#     def is_same_block(ref_span: dict, candidate_span: dict, x0_threshold: float = 30.0) -> bool:
#         x0_ref = ref_span["bbox"][0]
#         x0_candidate = candidate_span["bbox"][0]
#         return abs(x0_ref - x0_candidate) <= x0_threshold
#
#     def is_high_level(span):
#         return 1 == get_level(span)
#
#     graph = {"knowledge": []}
#     stack = []
#     last_heading_span = None
#     i = 0
#
#     # --- Check and prepend default heading if needed ---
#     while i < len(spans) and not spans[i]["text"].strip():
#         i += 1  # skip empty
#
#     if i < len(spans):
#         first_span = spans[i]
#         if get_level(first_span) is None:
#             # Add default heading node
#             default_style = heading_styles_sorted[0]
#             default_node = {
#                 "type": "heading",
#                 "level": 1,
#                 "text": "Untitled Section",
#                 "page_number": first_span.get("page_number", 1),
#                 "style": {
#                     "font": default_style["font"],
#                     "size": round(default_style["size"], 2),
#                     "color": default_style["color"],
#                     "background_color": default_style.get("background_color", "#ffffff")
#                 },
#                 "children": []
#             }
#             graph["knowledge"].append(default_node)
#             stack.append(default_node)
#             last_heading_span = {
#                 "font": default_style["font"],
#                 "size": default_style["size"],
#                 "color": default_style["color"],
#                 "bbox": first_span["bbox"]
#             }
#
#     # --- Process all spans ---
#     for span in spans:
#         text = span["text"].strip()
#         if not text:
#             continue
#
#         font = span["font"]
#         size = round(span["size"], 2)
#         color = span["color"]
#         bgcolor = span.get("background_color", "#ffffff")
#         page_number = span.get("page_number")
#         style = {
#             "font": font,
#             "size": size,
#             "color": color,
#             "background_color": bgcolor
#         }
#
#         level = get_level(span)
#
#         if level:  # Заголовок
#             node = {
#                 "type": "heading",
#                 "level": level,
#                 "text": text,
#                 "page_number": page_number,
#                 "style": style,
#                 "children": []
#             }
#
#             while stack and stack[-1]["level"] >= level:
#                 stack.pop()
#
#             if stack:
#                 stack[-1]["children"].append(node)
#             else:
#                 graph["knowledge"].append(node)
#
#             stack.append(node)
#             last_heading_span = span
#
#         else:  # Обычный текст
#             if not stack:
#                 continue  # нет активного заголовка
#
#             if last_heading_span and not is_same_block(last_heading_span, span):
#                 continue
#
#             stack[-1]["children"].append({
#                 "type": "text",
#                 "style": style,
#                 "text": text
#             })
#
#     return graph


def is_heading(span: Dict[str, Any], heading_features: List[Dict[str, Any]]) -> bool:
    for feature in heading_features:
        if (
            span["font"] == feature["font"]
            and approx_equal(span["size"], feature["size"], REL_TOL)
            and span["color"].lower() == feature["color"].lower()
        ):
            return True
    return False


def get_heading_level(span: Dict[str, Any], heading_features: List[Dict[str, Any]]) -> int:
    for idx, feature in enumerate(heading_features):
        if (
            span["font"] == feature["font"]
            and approx_equal(span["size"], feature["size"], REL_TOL)
            and span["color"].lower() == feature["color"].lower()
        ):
            return idx + 1  # уровни начинаются с 1
    return 0


if __name__ == "__main__":
    import os
    from core.utils import custom_print, create_local_logger, save_json
    from block_parser.block_fun.pdf_span_parser import get_all_spans

    HEADING_FEATURES = [
        {"font": "AvenirLTStd-Medium", "size": 14.0, "color": "#24408f"},
        {"font": "AvenirLTStd-Light", "size": 12.0, "color": "#d2232a"},
        {"font": "AvenirLTStd-Light", "size": 12.0, "color": "#24408f"},
        {"font": "AvenirLTStd-LightOblique", "size": 10.0, "color": "#d2232a"},
        {"font": "Avenir-LightOblique", "size": 10.0, "color": "#d2232a"},
        {"font": "AvenirLTStd-Heavy", "size": 10.0, "color": "#231f20"},
    ]

    DIR = "../../data/books/en_ext"
    PDF_FILE = "Easy Paediatrics.pdf"
    JSON_GRAPH_PATH = "../../tests/data/knowledge_graph.json"

    logger = create_local_logger()
    pdf_path = os.path.join(DIR, PDF_FILE)

    JSON_OUTPUT_PATH = "../tests/data/output.json"

    PAGES = list(range(81, 85))
    # PAGES = [81]

    pages_spans = get_all_spans(pdf_path, PAGES)
    graph = build_global_knowledge_graph(pages_spans, HEADING_FEATURES)

    custom_print("knowledge_graph:", graph, width=180)
    save_json(graph, JSON_GRAPH_PATH, logger)
