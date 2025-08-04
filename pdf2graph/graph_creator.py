from typing import List, Dict, Any
from tqdm import tqdm
from pdf2graph.toc.toc_creator import get_json_toc


def spans2tree_graph(
        spans: List[Dict[str, Any]],
        root_title: str,
        meta: Dict[str, Any] = None
) -> Dict[str, Any]:
    """
    Строит дерево (граф) из spанов:
    - Корень — root_title (например, имя PDF).
    - В корне есть meta с ключом 'toc' (и другими по желанию).
    """
    spans = sorted(
        spans,
        key=lambda s: (
            s.get("page_number", 0),
            s.get("block_index", 0),
            s.get("line_index", 0)
        )
    )
    heading_levels = [
        int(span["level"]) for span in spans
        if span.get("is_heading", False) and "level" in span
    ]
    max_heading_level = max(heading_levels) if heading_levels else 6

    # Формируем meta-данные
    meta_dict = dict(meta) if meta else {}
    meta_dict["toc"] = get_json_toc(spans)

    root = {
        "title": root_title,
        "level": 0,
        "children": [],
        "meta": meta_dict
    }
    stack = [root]

    for span in tqdm(spans, desc="Processing", ncols=100):
        text = span.get("text", "").strip()
        if not text:
            continue

        if span.get("is_heading", False) and "level" in span:
            level = min(max(1, int(span["level"])), max_heading_level)
            node = {
                "title": text,
                "level": level,
                "page_number": span.get("page_number"),
                "children": []
            }
            while stack and stack[-1]["level"] >= level:
                stack.pop()
            stack[-1]["children"].append(node)
            stack.append(node)
        else:
            parent = stack[-1]
            if parent["children"] and isinstance(parent["children"][-1], dict) and parent["children"][-1].get(
                    "type") == "text":
                parent["children"][-1]["text"] += "\n" + text
            else:
                parent["children"].append({
                    "type": "text",
                    "text": text
                })

    return root

# --- Пример использования ---
# toc = get_json_toc(spans)
# graph = spans_to_tree_graph_with_meta(spans, root_title="Easy Paediatrics.pdf", toc=toc, meta={"authors": ["Smith", "Jones"]})
# import json; print(json.dumps(graph, ensure_ascii=False, indent=2))
