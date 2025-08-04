import re
from typing import List, Dict, Any


def get_json_toc(spans: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Строит многоуровневое содержание (TOC) из списка спанов с заголовками.
    - Объединяет подряд идущие заголовки одинакового уровня, page_number, font, size, color.
    - Каждый узел содержит title, level, page_number, children.
    """
    # Сортируем для корректного порядка
    spans = sorted(
        spans,
        key=lambda s: (s.get("page_number", 0), s.get("block_index", 0), s.get("line_index", 0))
    )

    # Сначала объединим разбитые заголовки
    merged_headings = []
    n = len(spans)
    i = 0
    while i < n:
        span = spans[i]
        if span.get("is_heading", False) and "level" in span and span.get("text", "").strip():
            text = span["text"].strip()
            level = int(span["level"])
            page_number = span.get("page_number")
            style = (level, page_number, span.get("font"), span.get("size"), span.get("color"))
            # Собираем все последующие спаны с тем же стилем и уровнем, идущие подряд
            j = i + 1
            texts = [text]
            while j < n:
                next_span = spans[j]
                if (next_span.get("is_heading", False)
                    and int(next_span.get("level")) == level
                    and next_span.get("page_number") == page_number
                    and next_span.get("font") == span.get("font")
                    and next_span.get("size") == span.get("size")
                    and next_span.get("color") == span.get("color")
                    and next_span.get("text", "").strip()):
                    texts.append(next_span["text"].strip())
                    j += 1
                else:
                    break
            merged_headings.append({
                "title": " ".join(texts),
                "level": level,
                "page_number": page_number
            })
            i = j
        else:
            i += 1

    if not merged_headings:
        return []

    max_heading_level = max(h["level"] for h in merged_headings)

    # Теперь строим TOC с вложенностью
    toc = []
    stack = []

    for h in merged_headings:
        node = {
            "title": h["title"],
            "level": min(max(1, h["level"]), max_heading_level),
            "page_number": h["page_number"],
            "children": []
        }
        # Найти родителя — последний с уровнем < текущего
        while stack and stack[-1]["level"] >= node["level"]:
            stack.pop()
        if stack:
            stack[-1]["children"].append(node)
        else:
            toc.append(node)
        stack.append(node)

    return toc


def get_markdown_toc(md: str, toc_title: str = "Custom contents") -> str:
    """
    Строит markdown-содержание с кликабельными ссылками на заголовки.
    """
    toc_lines = [f"# {toc_title}", ""]
    header_pattern = re.compile(r"^(#{1,6})\s+(.+)$")
    for line in md.splitlines():
        m = header_pattern.match(line.strip())
        if m:
            level = len(m.group(1))
            title = m.group(2).strip()
            anchor = slugify(title)
            indent = '  ' * (level - 1)
            toc_lines.append(f"{indent}- [{title}](#{anchor})")
    toc_lines.append("")
    return "\n".join(toc_lines)


def slugify(text):
    """
    Преобразует текст заголовка в якорь (anchor) по стилю markdown.
    """
    text = text.lower()
    text = re.sub(r"[^\w\s-]", '', text)  # Удалить спецсимволы кроме пробелов и дефиса
    text = re.sub(r"\s+", '-', text)      # Пробелы заменить на дефис
    return text


#  ==== Пример использования ====
if __name__ == "__main__":
    import os
    import json
    from core.utils import load_json

    # === ПУТИ К ФАЙЛАМ ===
    DATA_DIR = "../data"
    SPANS_PATH: str = os.path.join(DATA_DIR, "spans.json")
    FULL_MARKDOWN_PATH: str = os.path.join(DATA_DIR, "full_markdown.md")
    spans = load_json(SPANS_PATH)
    toc = get_json_toc(spans)

    print(json.dumps(toc, ensure_ascii=False, indent=2))
    print("="*160)

    with open(FULL_MARKDOWN_PATH, "r",  encoding="utf-8") as f:
        markdown_text = f.read()
        toc_md = get_markdown_toc(markdown_text)
        print(toc_md)

    full_markdown = toc_md + "\n" + markdown_text
    with open(FULL_MARKDOWN_PATH, "w", encoding="utf-8") as f:
        f.write(full_markdown)
        print(f"Markdown document saved '{FULL_MARKDOWN_PATH}'")
