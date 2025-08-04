from typing import List, Dict, Any

from pdf2graph.toc.toc_creator import get_markdown_toc

BLUE_MARKERS = ('•', '-', '*', '▪', '‣', '●')


def create_markdown_doc(spans: List[Dict[str, Any]], source: str) -> str:
    markdown_by_page = spans_to_markdown_by_page(spans)
    full_markdown = glue_pages(markdown_by_page)
    toc_md = get_markdown_toc(full_markdown, toc_title="Custom contents")
    full_markdown = f"# Source:{source}\n\n" + toc_md + "\n" + "# End of custom contents\n" + full_markdown
    return full_markdown


def spans_to_markdown_by_page(
    spans: List[Dict[str, Any]]
) -> Dict[int, str]:
    """
    Для каждой страницы формирует markdown:
    - Заголовки (is_heading + одинаковый стиль) объединяет в один.
    - Всё остальное — просто текст.
    :return: {page_number: markdown_str}
    """
    spans = sorted(
        spans,
        key=lambda s: (s.get("page_number", 0), s.get("block_index", 0), s.get("line_index", 0))
    )

    # Определяем максимальный уровень заголовка автоматически
    heading_levels = [
        int(span["level"]) for span in spans
        if span.get("is_heading", False) and "level" in span
    ]
    max_heading_level = max(heading_levels) if heading_levels else 6

    pages: Dict[int, List[str]] = {}
    n = len(spans)
    i = 0
    while i < n:
        span = spans[i]
        page_num = span.get("page_number", 0)
        text = span["text"].strip()
        if not text:
            i += 1
            continue

        if page_num not in pages:
            pages[page_num] = []

        # Объединение подряд идущих заголовков одинакового стиля и уровня
        if span.get("is_heading", False) and "level" in span:
            level = min(max(1, int(span["level"])), max_heading_level)
            style = (span.get("font"), span.get("size"), span.get("color"), level)
            header_texts = [text]
            j = i + 1
            while j < n:
                next_span = spans[j]
                next_text = next_span["text"].strip()
                next_page = next_span.get("page_number", 0)
                next_style = (
                    next_span.get("font"),
                    next_span.get("size"),
                    next_span.get("color"),
                    next_span.get("level"),
                )
                if (
                    next_page == page_num and
                    next_span.get("is_heading", False)
                    and next_style == style
                    and next_text
                ):
                    header_texts.append(next_text)
                    j += 1
                else:
                    break
            # Добавляем пустую строку перед заголовком, если не в начале страницы
            if pages[page_num] and pages[page_num][-1]:
                pages[page_num].append("")
            pages[page_num].append(f"{'#' * level} {' '.join(header_texts)}")
            pages[page_num].append("")
            i = j
            continue

        # Обычный текст
        pages[page_num].append(text)
        i += 1

    # Привести к {page_number: markdown_text}
    return {p: "\n".join(lines) for p, lines in pages.items()}


def glue_pages(pages: Dict[int, str]) -> str:
    """
    Склеивает словарь страниц в один markdown-документ.
    Между страницами добавляется явный разделитель.
    """
    # Чтобы порядок был корректным, сортируем по номеру страницы
    sorted_pages = [pages[num] for num in sorted(pages)]
    # Добавляем разделитель между страницами, например '\n\n---\n\n'
    return "\n\n---\n\n".join(sorted_pages)


#  ==== Пример использования ====
if __name__ == "__main__":
    import os
    from core.utils import load_json

    # === ПУТИ К ФАЙЛАМ ===
    DATA_DIR = "./data"
    SPANS_PATH: str = os.path.join(DATA_DIR, "spans.json")
    FULL_MARKDOWN_PATH: str = os.path.join(DATA_DIR, "full_markdown.md")
    SOURCE = "Easy Paediatrics.pdf"

    PAGES = [138, 139, 140, 141, 142, 143]
    PAGES = None

    spans = load_json(SPANS_PATH)

    if PAGES:
        markdown_by_page_ = spans_to_markdown_by_page(spans)
        markdown_by_page_ = {page_num: content for page_num, content in markdown_by_page_.items() if page_num in PAGES}
        full_markdown_ = glue_pages(markdown_by_page_)
        toc_md_ = get_markdown_toc(full_markdown_, toc_title="Custom contents")
        full_markdown_ = f"# Source:{SOURCE}\n\n" + toc_md_ + "\n" + "# End of custom contents\n" + full_markdown_

        for page_num, md in markdown_by_page_.items():
            print(f"\n--- PAGE {page_num} ---\n{md}\n")
    else:
        full_markdown_ = create_markdown_doc(spans, source=SOURCE)

    with open(FULL_MARKDOWN_PATH, "w", encoding="utf-8") as f:
        f.write(full_markdown_)
        print(f"Markdown document saved '{FULL_MARKDOWN_PATH}'")
