import re
from typing import List, Tuple
import fitz  # PyMuPDF


def parse_pdf_toc(filename: str, max_toc_pages: int = 12) -> List[Tuple[str, int]]:
    doc = fitz.open(filename)
    toc_entries = []
    keywords_to_ignore = {"contents", "index", "contributors", "abbreviations"}

    for page_num in range(min(max_toc_pages, len(doc))):
        text = doc[page_num].get_text()
        lines = merge_lines_with_page_numbers(text.splitlines())  # <-- склейка здесь

        for line in lines:
            line = line.strip()
            if not line:
                continue

            match = re.search(r"(.*?)\.{2,}\s*(\d{1,4})$", line)
            if not match:
                match = re.search(r"(.*?)\s+(\d{1,4})$", line)

            if match:
                title = clean_title(match.group(1))
                page_number = int(match.group(2))

                if len(title) > 2 and not any(keyword in title.lower() for keyword in keywords_to_ignore):
                    toc_entries.append((title, page_number))

    return toc_entries


def merge_lines_with_page_numbers(lines: List[str]) -> List[str]:
    """
    Склеивает строки оглавления, если текст главы перенесён на несколько строк.
    Считает, что строка заканчивается номером страницы.
    """
    merged_lines = []
    buffer = ""
    page_number_pattern = re.compile(r".*\s(\d{1,4})$")

    for line in lines:
        line = line.strip()
        if not line:
            continue

        if buffer:
            buffer += " " + line
        else:
            buffer = line

        if page_number_pattern.match(buffer):
            merged_lines.append(buffer)
            buffer = ""

    if buffer:
        merged_lines.append(buffer)

    return merged_lines


def clean_title(title: str) -> str:
    title = title.replace('\u2002', ' ').replace('\t', ' ')
    title = re.sub(r'\.{2,}', '', title)
    title = re.sub(r'\s+', ' ', title)
    return title.strip()


def clean_and_filter_toc(toc: List[Tuple[str, int]]) -> List[Tuple[str, int]]:
    filtered = []

    for title, page in toc:
        title = clean_title(title)

        if len(title) < 3:
            continue
        if re.fullmatch(r"\d+(\.\d+)?", title):
            continue
        if "%" in title:
            continue
        if "height" in title.lower() or "weight" in title.lower():
            continue
        if re.match(r"^\d+\s*(months|years)?$", title, re.I):
            continue
        if any(word in title.lower() for word in {"contents", "index", "contributors", "abbreviations"}):
            continue

        filtered.append((title, page))

    return filtered


def parse_simple_pdf_toc(filename: str, max_toc_pages: int = 10) -> List[Tuple[str, int]]:
    doc = fitz.open(filename)
    toc_entries = []
    line_pattern = re.compile(r"^\s*(\d+)\s+(.+?)\s+(\d{1,4})\s*$")

    for page_num in range(min(max_toc_pages, len(doc))):
        text = doc[page_num].get_text()
        lines = merge_lines_with_page_numbers(text.splitlines())

        for line in lines:
            line = line.strip()
            if not line:
                continue

            match = line_pattern.match(line)
            if match:
                title = clean_title(match.group(2))
                page_number = int(match.group(3))
                toc_entries.append((title, page_number))

    return toc_entries


def parse_dot_leader_toc(filename: str, max_toc_pages: int = 10) -> List[Tuple[str, int]]:
    doc = fitz.open(filename)
    toc_entries = []
    dot_pattern = re.compile(r"^(.*?)\s*\.{2,}\s*(\d{1,4})$")

    for page_num in range(min(max_toc_pages, len(doc))):
        text = doc[page_num].get_text()
        lines = merge_lines_with_page_numbers(text.splitlines())

        for line in lines:
            line = line.strip()
            if not line:
                continue

            match = dot_pattern.match(line)
            if match:
                title = clean_title(match.group(1))
                page_number = int(match.group(2))

                if len(title) < 3:
                    continue
                if re.fullmatch(r"\d+(\.\d+)?", title):
                    continue
                if "%" in title:
                    continue
                if "height" in title.lower() or "weight" in title.lower():
                    continue
                if re.match(r"^\d+\s*(months|years)?$", title, re.I):
                    continue

                toc_entries.append((title, page_number))

    return toc_entries


def parse_toc_pipeline(filename: str, max_toc_pages: int = 16) -> List[Tuple[str, int]]:
    parsers = [
        parse_pdf_toc,
        parse_simple_pdf_toc,
        parse_dot_leader_toc
    ]

    for parser_func in parsers:
        print(f"parsing with {parser_func.__name__}...")
        toc = parser_func(filename, max_toc_pages=max_toc_pages)
        toc = clean_and_filter_toc(toc)
        if len(toc) > 10:
            return toc

    return []


if __name__ == "__main__":
    import os

    BOOK_DIR = r"../data/books/en_ext"
    PDF_FILES = [
        "Easy Paediatrics.pdf",
        "Illustrated-Textbook-of-Paediatrics-6th-ed.pdf",
        "Nelson-essentials-of-pediatrics.pdf",
        "Guide-to-Common-Childhood-Infections-2023_Final-Approved.pdf",
        "Paediatric_Protocols_4th_Edition_(MPA Version)_2nd_Print_Aug_2019.pdf"
    ]

    for pdf_file in PDF_FILES:
        print(f"{pdf_file}:")
        file_path = os.path.join(BOOK_DIR, pdf_file)
        toc = parse_toc_pipeline(file_path, max_toc_pages=16)
        if toc:
            for title, page in toc:
                print(f"{title} — starts at page {page}")
        else:
            print("TOC not found.")
        print("=" * 120)
