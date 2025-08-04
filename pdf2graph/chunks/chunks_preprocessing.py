"""
Модуль для разбиения структурированных markdown-документов (книг, мануалов и пр.) на смысловые чанки
по пользовательскому оглавлению (Custom contents), с добавлением расширенных метаданных для каждой части.

Основные функции:
- parse_custom_contents: извлекает оглавление из markdown между заданными маркерами.
- find_anchors_in_text: находит заголовки в тексте и соотносит их с anchor'ами из оглавления.
- split_markdown_into_chunks: разбивает markdown по anchor'ам на чанки с расширенными метаданными.
- extract_source: извлекает источник (имя файла) из первой строки markdown-документа.

Каждый чанк содержит:
- исходный текст,
- уровень и иерархию из оглавления,
- anchor, путь, источник,
- расчетную длину (символы/слова/токены).

Модуль подходит для подготовки базы знаний под Agentic Workflow/LLM retrieval/semantic search.

Автор: <твой ник или дата>
"""

import re
from typing import List, Dict, Optional, Tuple, Any, TypedDict
from pdf2graph.utils import normalize_text


def split_markdown_into_chunks(md: str) -> List["MarkdownChunk"]:
    toc_dict = parse_custom_contents(md)
    anchors = find_anchors_in_text(md, toc_dict)
    source = extract_source(md)
    chunks = split_markdown_into_chunks_with_toc(md, toc_dict, anchors, source=source)
    return chunks


def parse_custom_contents(
        md: str,
        start_marker: str = "Custom contents",
        end_marker: str = "End of custom contents"
) -> Dict[str, Dict]:
    """
    Извлекает и парсит блок Custom contents из markdown-документа.

    Аргументы:
        md: Строка, содержащая весь markdown-документ.
        start_marker: Текст после #, обозначающий начало блока (по умолчанию "Custom contents").
        end_marker: Текст после #, обозначающий конец блока (по умолчанию "End of custom contents").

    Возвращает:
        toc: Dict[str, Dict] —
            словарь anchor → {
                "header": str,      # текст заголовка
                "level": int,       # уровень вложенности (1 = корень)
                "path": List[str],  # список всех заголовков до этого пункта
                "anchor": str       # anchor (якорь, из markdown-ссылки)
            }

    Исключения:
        ValueError, если блок не найден.
    """
    custom_md = extract_custom_contents_md(md, start_marker, end_marker)
    if not custom_md:
        raise ValueError("Custom contents block not found or incorrect in document.")

    toc: Dict[str, Dict] = {}
    stack: List[str] = []
    for line in custom_md.splitlines():
        m = re.match(r'^(\s*)-\s*\[(.+?)\]\(#([^)]+)\)', line)
        if m:
            indent, header, anchor = m.groups()
            header = normalize_text(header)
            # Каждый уровень = 2 пробела или 1 таб
            level = indent.count('  ') + indent.count('\t') + 1
            # Обрезаем стек до текущего уровня и добавляем заголовок
            stack = stack[:level - 1]
            stack.append(header)
            toc[anchor] = {
                "header": header,
                "level": level,
                "path": stack.copy(),
                "anchor": anchor
            }
    return toc


def find_anchors_in_text(md: str, toc_dict: Dict[str, Dict]) -> List[Tuple[str, int]]:
    """
    Возвращает список (anchor, start_line), если в строке встречается заголовок, совпадающий с заголовком из toc_dict.
    Не вычисляет anchor, а использует только те, что в toc_dict.
    """
    anchors = []
    lines = md.splitlines()
    # Сопоставление header -> anchor (могут быть неуникальные, но обычно уникальны)
    header_to_anchor = {info["header"]: anchor for anchor, info in toc_dict.items()}

    for idx, line in enumerate(lines):
        m = re.match(r"^(#{1,6})\s+(.+)", line.strip())
        if m:
            header = normalize_text(m.group(2).strip())
            anchor = header_to_anchor.get(header)
            if anchor:
                anchors.append((anchor, idx))
    return anchors


class ChunkMetadata(TypedDict, total=False):
    header: Optional[str]
    level: Optional[int]
    path: Optional[List[str]]
    anchor: Optional[str]
    source_: Optional[str]
    length_chars: int
    length_words: int
    length_tokens: float


class MarkdownChunk(TypedDict):
    text: str
    header: Optional[str]
    level: Optional[int]
    path: Optional[List[str]]
    anchor: Optional[str]
    metadata: ChunkMetadata


def split_markdown_into_chunks_with_toc(
        md: str,
        toc_dict: Dict[str, Dict[str, Any]],
        anchors: List[Tuple[str, int]],
        source: Optional[str] = None,
        custom_contents_md: Optional[str] = None
) -> List[MarkdownChunk]:
    """
    Делит markdown-документ на смысловые чанки по anchor'ам (якорям из Custom contents),
    и добавляет метаданные к каждому чанку. В конец списка добавляет специальный чанк с Custom contents (TOC).

    Аргументы:
        md: Строка с полным markdown-документом.
        toc_dict: Словарь anchor -> инфо из Custom contents ({header, level, path, anchor}).
        anchors: Список кортежей (anchor, start_line_index), упорядоченных как в документе.
        source: Имя исходного документа или путь к файлу (будет добавлен в metadata).
        custom_contents_md: (опционально) markdown-текст блока Custom contents.

    Возвращает:
        Список чанков, включая отдельный чанк-TOC.
    """
    lines = md.splitlines()
    chunks: List[MarkdownChunk] = []
    for i, (anchor, start) in enumerate(anchors):
        # Определяем конец чанка — старт следующего anchor или конец документа
        end = anchors[i + 1][1] if i + 1 < len(anchors) else len(lines)
        content = "\n".join(lines[start:end]).strip()
        node = toc_dict.get(anchor, {})

        header = node.get("header")
        level = node.get("level")
        path = node.get("path")

        words = content.split()
        length_chars = len(content)
        length_words = len(words)
        length_tokens = int(length_words * 1.3)  # Примерно; замените на токенизатор при необходимости

        chunk: MarkdownChunk = {
            "text": content,
            "header": header,
            "level": level,
            "path": path,
            "anchor": anchor,
            "metadata": {
                "header": header,
                "level": level,
                "path": path,
                "anchor": anchor,
                "source": source,
                "length_chars": length_chars,
                "length_words": length_words,
                "length_tokens": length_tokens
            }
        }
        chunks.append(chunk)

    # === Добавляем отдельный чанк Custom contents (TOC) ===
    if custom_contents_md is None:
        custom_contents_md = extract_custom_contents_md(md)

    if custom_contents_md:
        custom_contents_md = normalize_text(custom_contents_md)
        words = custom_contents_md.split()
        chunk_toc: MarkdownChunk = {
            "text": "# Custom contents:\n" + custom_contents_md,
            "header": "Custom contents",
            "level": 0,
            "path": ["Custom contents"],
            "anchor": "custom-contents",
            "metadata": {
                "header": "Custom contents",
                "level": 0,
                "path": ["Custom contents"],
                "anchor": "custom-contents",
                "source": source,
                "length_chars": len(custom_contents_md),
                "length_words": len(words),
                "length_tokens": int(len(words) * 1.3)
            }
        }
        chunks.append(chunk_toc)

    return chunks


def extract_source(md: str) -> Optional[str]:
    """
    Ищет строку # Source:... в начале markdown-документа.
    Возвращает текст после двоеточия, либо None.
    """
    m = re.search(r'^\s*#\s*Source\s*:\s*(.+)', md, re.I | re.M)
    return m.group(1).strip() if m else None


def extract_custom_contents_md(
    md: str,
    start_marker: str = "Custom contents",
    end_marker: str = "End of custom contents"
) -> Optional[str]:
    """
    Извлекает markdown-текст блока Custom contents из полного markdown-документа.
    Возвращает только строки между # Custom contents и # End of custom contents,
    либо None, если не найден.
    """
    lines = md.splitlines()
    start = end = None
    for i, line in enumerate(lines):
        if re.match(r'^\s*#\s*' + re.escape(start_marker) + r'\s*$', line, re.I):
            start = i
        if re.match(r'^\s*#\s*' + re.escape(end_marker) + r'\s*$', line, re.I):
            end = i
            break
    if start is None or end is None or end <= start:
        return None
    content_lines = lines[start + 1:end]
    return "\n".join(content_lines).strip()


# ==== Пример использования ====
if __name__ == "__main__":
    import os
    from core.utils import save_json

    DATA_DIR = "../data"
    MARKDOWN_DIR = "../data/markdowns/"
    MARKDOWN_FILE = "Easy Paediatrics.md"
    CHUNKS_FILE = "chunks.json"

    md_path = os.path.join(MARKDOWN_DIR, MARKDOWN_FILE)
    with open(md_path, "r", encoding="utf-8") as file:
        markdown_text_ = file.read()

    chunks_ = split_markdown_into_chunks(markdown_text_)

    # toc_dict_ = parse_custom_contents(markdown_text_)
    # anchors_ = find_anchors_in_text(markdown_text_, toc_dict_)
    # source_ = extract_source(markdown_text_)
    # chunks_ = split_markdown_into_chunks_with_toc(markdown_text_, toc_dict_, anchors_, source=source_)

    chunks_path = os.path.join(DATA_DIR, CHUNKS_FILE)
    save_json(chunks_, chunks_path)
