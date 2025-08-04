import re
from typing import List, Tuple
import fitz


def parse_pdf_toc(filename: str, max_toc_pages: int = 12) -> List[Tuple[str, int]]:
    doc = fitz.open(filename)
    toc_entries = []
    keywords_to_ignore = {"contents", "index", "contributors", "abbreviations"}

    for page_num in range(min(max_toc_pages, len(doc))):
        text = doc[page_num].get_text()
        lines = text.splitlines()

        i = 0
        while i < len(lines) - 1:
            line = lines[i].strip()
            next_line = lines[i + 1].strip()

            if not line or not next_line:
                i += 1
                continue

            if next_line.isdigit():
                title = clean_title(line)
                page_number = int(next_line)

                if len(title) > 2 and not any(keyword in title.lower() for keyword in keywords_to_ignore):
                    toc_entries.append((title, page_number))
                i += 2
            else:
                i += 1

    return toc_entries


def parse_simple_pdf_toc(filename: str, max_toc_pages: int = 10) -> List[Tuple[str, int]]:
    doc = fitz.open(filename)
    toc_entries = []

    # Новый паттерн: номер название номер_страницы
    line_pattern = re.compile(r"^\s*(\d+)\s+(.+?)\s+(\d{1,4})\s*$")

    for page_num in range(min(max_toc_pages, len(doc))):
        text = doc[page_num].get_text()
        lines = text.splitlines()

        for line in lines:
            line = line.strip()
            if not line:
                continue

            match = line_pattern.match(line)
            if match:
                # 1-я группа — номер главы (не нужен)
                title = match.group(2).strip()
                page_number = int(match.group(3))
                toc_entries.append((title, page_number))
            else:
                # Можно отдельно обрабатывать SECTION X (если захочешь)
                pass

    return toc_entries


def parse_dot_leader_toc(filename: str, max_toc_pages: int = 10) -> List[Tuple[str, int]]:
    doc = fitz.open(filename)
    toc_entries = []
    dot_pattern = re.compile(r"^(.*?)\s*\.{2,}\s*(\d{1,4})$")

    for page_num in range(min(max_toc_pages, len(doc))):
        text = doc[page_num].get_text()
        lines = text.splitlines()

        for line in lines:
            line = line.strip()
            if not line:
                continue

            match = dot_pattern.match(line)
            if match:
                title = match.group(1).strip()
                page_number = int(match.group(2))

                # ---------------------- ФИЛЬТРАЦИЯ ----------------------
                if len(title) < 3:  # слишком короткие
                    continue
                if re.fullmatch(r"\d+(\.\d+)?", title):  # чисто число типа "6.5" или "104.6"
                    continue
                if "%" in title:  # проценты
                    continue
                if "Height" in title or "weight" in title:  # таблицы измерений
                    continue
                if re.match(r"^\d+\s*(months|years)?$", title, re.I):  # возраст типа "6 years"
                    continue
                # --------------------------------------------------------

                toc_entries.append((title, page_number))

    return toc_entries


def parse_paediatrics_child_health_toc(filename: str, max_toc_pages: int = 16, page_num: int = 5) -> List[Tuple[str, int]]:
    """
    Специальный парсер для Paediatrics-and-Child-Health.pdf
    Только 6-я страница! (индексация с 0)
    """
    doc = fitz.open(filename)
    toc_entries = []

    if page_num >= len(doc):
        return []

    text = doc[page_num].get_text()
    lines = text.splitlines()

    line_pattern = re.compile(r"^(.*?)\s*,\s*(\d{1,4})$")

    for line in lines:
        line = line.strip()
        if not line:
            continue

        match = line_pattern.match(line)
        if match:
            title = match.group(1).strip()
            page_number = int(match.group(2))
            toc_entries.append((title, page_number))

    return toc_entries


def parse_toc_pipeline(filename: str, max_toc_pages: int = 16) -> List[Tuple[str, int]]:
    """
    Универсальная функция для парсинга TOC из PDF:
    Пробует разные стратегии (пары строк, простая строка, через точки).
    Фильтрует результат в конце.
    """
    parse_by_page = lambda filename, max_toc_pages: parse_paediatrics_child_health_toc(filename,
                                                                                       max_toc_pages,
                                                                                       page_num=5)
    parsers = [
        parse_by_page,
        parse_pdf_toc,
        parse_simple_pdf_toc,
        parse_dot_leader_toc
    ]

    for parser_func in parsers:
        print(f"parsing with {parser_func.__name__}...")
        toc = parser_func(filename, max_toc_pages=max_toc_pages)
        toc = clean_and_filter_toc(toc)
        if len(toc) > 10:  # Успех: если после фильтрации осталось достаточно глав
            return toc

    return []  # Ничего не нашли


def merge_lines_smart(lines: List[str]) -> List[str]:
    """
    Склеивает строки оглавления более аккуратно:
    - Если строка НЕ заканчивается числом (номером страницы), значит, это перенос.
    - Следующая строка добавляется к текущей.
    """
    merged_lines = []
    buffer = ""

    page_number_pattern = re.compile(r".*?(\d{1,4})\s*$")  # Номер страницы в конце строки

    for line in lines:
        line = line.strip()
        if not line:
            continue

        if buffer:
            buffer += " " + line
        else:
            buffer = line

        # Проверяем: заканчивается строка на номер страницы или нет
        if page_number_pattern.match(buffer):
            merged_lines.append(buffer.strip())
            buffer = ""

    # Если вдруг в конце что-то осталось
    if buffer:
        merged_lines.append(buffer.strip())

    return merged_lines


def clean_title(title: str) -> str:
    # Убираем невидимые символы и многоточия
    title = title.replace('\u2002', ' ').replace('\t', ' ')
    title = re.sub(r'\.{2,}', '', title)  # убираем длинные ряды точек
    title = re.sub(r'\s+', ' ', title)  # нормализуем пробелы
    return title.strip()


def clean_and_filter_toc(toc: List[Tuple[str, int]]) -> List[Tuple[str, int]]:
    """
    Очищает и фильтрует список TOC после парсинга.
    Убирает мусорные записи (цифры, проценты, Height, возраст и т.п.).
    """
    filtered = []

    for title, page in toc:
        title = title.replace('\u2002', ' ').replace('\t', ' ')
        title = re.sub(r'\.{2,}', '', title)  # убираем длинные ряды точек
        title = re.sub(r'\s+', ' ', title)  # нормализуем пробелы
        title = title.strip()

        if len(title) < 3:
            continue
        if re.fullmatch(r"\d+(\.\d+)?", title):
            continue
        if "%" in title:
            continue
        if "Height" in title or "weight" in title:
            continue
        if re.match(r"^\d+\s*(months|years)?$", title, re.I):
            continue
        if any(word in title.lower() for word in {"contents", "index", "contributors", "abbreviations"}):
            continue

        filtered.append((title, page))

    return filtered


def check_pdf_text(filename, max_pages=10):
    doc = fitz.open(filename)
    for i in range(min(max_pages, len(doc))):
        page = doc[i]
        text = page.get_text().strip()
        print(f"Page {i+1}: {len(text)} chars")


if __name__ == "__main__":
    import os
    BOOK_DIR = r"../data/books/en_ext"
    PDF_FILES = [
        "Easy Paediatrics.pdf",
        "Illustrated-Textbook-of-Paediatrics-6th-ed.pdf",
        "Nelson-essentials-of-pediatrics.pdf",
        "Guide-to-Common-Childhood-Infections-2023_Final-Approved.pdf",
        "Paediatric_Protocols_4th_Edition_(MPA Version)_2nd_Print_Aug_2019.pdf",
        "current_diagnosis_and_treatment_pediatrics.pdf",
        "Paediatrics-and-Child-Health.pdf",
        "Oxford-Handbook-of-Pediatrics.pdf",
        "Manual_of_childhood_infections.pdf",
        "2022, CURRENT Medical Diagnosis and Treatment- Original.pdf"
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
        print("="*120)




