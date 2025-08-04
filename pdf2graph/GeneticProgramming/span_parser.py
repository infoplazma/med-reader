from typing import Tuple, List, Dict, Optional
from core.utils import pretty_print_json, page_generator, block_generator, custom_print, rgb_to_hex


def extract_spans(pdf_path: str, page_numbers: Optional[List[int]] = None) -> List[Dict]:

    spans = []

    try:
        for page_num, page in page_generator(pdf_path, page_numbers):
            for block_index, block in enumerate(block_generator(page)):

                if block.get("type") != 0:
                    continue

                for line_index, line in enumerate(block.get("lines", [])):
                    # Пропуск вертикального режима письма
                    if line['wmode'] != 0:
                        continue

                    for span in line.get("spans", []):
                        text = span.get("text", "").strip()
                        if not text:
                            continue

                        size = round(span.get("size", 0.0), 2)
                        font = span.get("font", "Unknown")
                        bbox = span.get("bbox", [0, 0, 0, 0])
                        # pretty_print_json(span)

                        # Get text color
                        raw_color = span.get("color")
                        color = raw_color if raw_color is not None else [0, 0, 0]
                        color = rgb_to_hex(color, is_background=False)

                        span_dict = {
                            "text": text,
                            "size": size,
                            "font": font,
                            "color": color,
                            "bbox": list(bbox),
                            "page_number": page_num,
                            "block_index": block_index,
                            "line_index": line_index
                        }

                        spans.append(span_dict)

    except Exception as e:
        print(f"Error processing PDF: {e}")

    return spans


# Пример использования
if __name__ == "__main__":
    import os
    from block_parser.block_fun.headers_extractor import get_main_text_properties

    PAGES = [55]  # [6]
    # PAGES = list(range(261, 271))

    BOOKS_DIR = "../../data/books/en_ext"

    PDF_FILE = "Guide-to-Common-Childhood-Infections-2023_Final-Approved.pdf"
    PDF_FILE = "Easy Paediatrics.pdf"
    PDF_FILE = "Paediatrics-and-Child-Health.pdf"
    # PDF_FILE = "Manual_of_childhood_infections.pdf"

    pdf_file_path = os.path.join(BOOKS_DIR, PDF_FILE)
    # get_footers(pdf_file_path, PAGES)

    extracted_spans = extract_spans(pdf_file_path, page_numbers=PAGES)
    print(f"BOOK:\"{PDF_FILE}\"")
    pretty_print_json(extracted_spans)
    main_style = get_main_text_properties(extracted_spans)
    custom_print("\nmain_style", main_style)

