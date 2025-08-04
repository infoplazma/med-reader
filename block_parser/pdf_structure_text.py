import json
import fitz  # PyMuPDF
import nltk
from nltk.tokenize import sent_tokenize
from typing import Dict, List, Any

nltk.download('punkt', quiet=True)


def clean_text(text: str) -> str:
    """Clean text by removing extra whitespace and normalizing."""
    return " ".join(text.strip().split())


def int_to_hex_color(color_int: int) -> str:
    """Convert PyMuPDF color integer to hex color code."""
    if color_int is None:
        return "#000000"  # Default to black if no color is specified
    r = (color_int >> 16) & 255
    g = (color_int >> 8) & 255
    b = color_int & 255
    return f"#{r:02x}{g:02x}{b:02x}"


def structure_text(pdf_path: str, page_numbers: List[int], font_size_threshold: float = 12.0) -> str:
    """Structure text from specified PDF pages for LLM analysis."""
    result = []

    try:
        # Open the PDF file using PyMuPDF
        doc = fitz.open(pdf_path)

        # Validate page numbers
        max_pages = doc.page_count
        for page_num in page_numbers:
            page_index = page_num - 1
            if 0 <= page_index < max_pages:
                # Load the page
                page = doc.load_page(page_index)
                page_text = ""
                blocks = []

                # Extract structured text as dictionary
                text_dict = page.get_text("dict")

                # Process blocks
                for block in text_dict.get("blocks", []):
                    if block["type"] != 0:  # Skip non-text blocks
                        continue
                    block_text = ""
                    block_lines = []
                    block_spans = []
                    max_font_size = 0.0

                    for line in block.get("lines", []):
                        line_text = ""
                        spans = []
                        for span in line.get("spans", []):
                            span_text = clean_text(span["text"])
                            if span_text:
                                line_text += span_text + " "
                                max_font_size = max(max_font_size, span["size"])
                                spans.append({
                                    "text": span_text,
                                    "font": span["font"],
                                    "size": span["size"],
                                    "bbox": span["bbox"],
                                    "color": int_to_hex_color(span.get("color"))
                                })

                        line_text = clean_text(line_text)
                        if line_text:
                            block_text += line_text + "\n"
                            block_lines.append({
                                "text": line_text,
                                "bbox": line["bbox"],
                                "spans": spans
                            })

                    block_text = clean_text(block_text)
                    if block_text:
                        # Determine block type
                        block_type = "Heading" if max_font_size >= font_size_threshold else "Description"

                        # Split block into sentences
                        sentences = []
                        current_pos = len(page_text)
                        for sent in sent_tokenize(block_text):
                            sent = clean_text(sent)
                            if sent:
                                sent_start = page_text.find(sent, current_pos)
                                if sent_start == -1:
                                    sent_start = current_pos
                                sent_end = sent_start + len(sent)
                                sentences.append({
                                    "text": sent,
                                    "start_pos": sent_start,
                                    "end_pos": sent_end
                                })
                                current_pos = sent_end

                        page_text += block_text + "\n"
                        blocks.append({
                            "type": block_type,
                            "text": block_text,
                            "bbox": block["bbox"],
                            "lines": block_lines,
                            "sentences": sentences
                        })

                page_text = clean_text(page_text)
                result.append({
                    "page_number": page_num,
                    "status": "success",
                    "text": page_text,
                    "blocks": blocks,
                    "page_dimensions": [page.rect.width, page.rect.height],
                    "metadata": {
                        "block_count": len(blocks),
                        "text_length": len(page_text)
                    }
                })
            else:
                result.append({
                    "page_number": page_num,
                    "status": f"error: page {page_num} out of range (1-{max_pages})",
                    "text": "",
                    "blocks": [],
                    "page_dimensions": [0, 0],
                    "metadata": {
                        "block_count": 0,
                        "text_length": 0
                    }
                })

        # Close the document
        doc.close()

    except Exception as e:
        result.append({
            "page_number": None,
            "status": f"error: {str(e)}",
            "text": "",
            "blocks": [],
            "page_dimensions": [0, 0],
            "metadata": {
                "block_count": 0,
                "text_length": 0
            }
        })

    return {"pages": result}


def extract_heading_description_blocks(structured_text: str) -> str:
    """Extract only Heading and Description blocks from structured text."""
    try:
        # Parse input JSON
        data = json.loads(structured_text)
        if not isinstance(data, dict) or "pages" not in data:
            return json.dumps({
                "error": "Invalid structured text format",
                "pages": []
            }, indent=2, ensure_ascii=False)

        result = []
        for page in data["pages"]:
            filtered_page = {
                "page_number": page["page_number"],
                "status": page["status"],
                "text": page["text"],
                "blocks": [],
                "page_dimensions": page["page_dimensions"],
                "metadata": page["metadata"]
            }

            if page["status"] != "success":
                result.append(filtered_page)
                continue

            # Filter blocks
            filtered_blocks = [
                block for block in page["blocks"]
                if block["type"] in ["Heading", "Description"]
            ]

            filtered_page["blocks"] = filtered_blocks
            filtered_page["metadata"]["block_count"] = len(filtered_blocks)
            result.append(filtered_page)

        return json.dumps({"pages": result}, indent=2, ensure_ascii=False)

    except json.JSONDecodeError:
        return json.dumps({
            "error": "Failed to parse structured text",
            "pages": []
        }, indent=2, ensure_ascii=False)
    except Exception as e:
        return json.dumps({
            "error": f"Error processing structured text: {str(e)}",
            "pages": []
        }, indent=2, ensure_ascii=False)


def clean_pdf_json_structure(
    pages: List[Dict],
    keep_full_text: bool = False,
    keep_blocks: bool = True,
    flatten_text_for_llm: bool = True
) -> List[Dict]:
    """
    Очищает структуру PDF-страниц.
    Добавляет llm_text, где контент сгруппирован по заболеваниям (по HEADING).
    :param pages: список страниц
    :param keep_full_text: сохранять ли поле "text" (полный исходный текст)
    :param keep_blocks: сохранить ли поле "blocks"
    :param flatten_text_for_llm: если True, то добавляет поле "llm_text" — плоский читаемый текст для анализа
    :return: список страниц
    """

    cleaned_pages = []

    for page in pages:
        cleaned_page = {"page_number": page.get("page_number")}
        blocks = page.get("blocks", [])

        # Опционально сохраняем блоки
        if keep_blocks:
            cleaned_page["blocks"] = [
                {
                    "type": block.get("type", "").strip(),
                    "text": block.get("text", "").strip()
                }
                for block in blocks
                if block.get("text", "").strip()
            ]

        # Формируем llm_text
        if flatten_text_for_llm:
            disease_sections = []
            current_heading = None
            current_section_texts = []

            for block in blocks:
                block_type = block.get("type", "").strip()
                block_text = block.get("text", "").strip()

                if not block_text:
                    continue

                if block_type.upper() == "HEADING":
                    # Завершаем предыдущую секцию
                    if current_heading is not None:
                        section_index = len(disease_sections)
                        disease_sections.append(
                            f"[{section_index}] {current_heading}:\n" + "\n".join(current_section_texts)
                        )
                    current_heading = block_text
                    current_section_texts = []
                elif current_heading:
                    current_section_texts.append(block_text)

            # Добавим последнюю секцию
            if current_heading and current_section_texts:
                section_index = len(disease_sections)
                disease_sections.append(
                    f"[{section_index}] {current_heading}:\n" + "\n".join(current_section_texts)
                )

            cleaned_page["llm_text"] = "\n\n".join(disease_sections)

        # Опционально сохраняем весь текст
        if keep_full_text and "text" in page and isinstance(page["text"], str):
            cleaned_page["text"] = page["text"].strip()

        cleaned_pages.append(cleaned_page)

    return cleaned_pages


# Example usage
if __name__ == "__main__":
    import os
    from core.utils import custom_print

    DIR = "../data/books/en_ext"
    PDF_FILE = "Easy Paediatrics.pdf"
    # PDF_FILE = "Guide-to-Common-Childhood-Infections-2023_Final-Approved.pdf"
    # PDF_FILE = "Manual_of_childhood_infections.pdf"
    pdf_path = os.path.join(DIR, PDF_FILE)  # Replace with actual PDF path

    JSON_OUTPUT_PATH = "../tests/data/output.json"
    # JSON_OUTPUT_PATH = "../tests/data/Manual_of_childhood_infections.json"

    PAGES = list(range(80, 85))
    # PAGES = [81]
    # PAGES = [8, 9]

    json_data = structure_text(pdf_path, PAGES)
    # print(result)
    # json_data = json.loads(result)
    with open(JSON_OUTPUT_PATH, 'w', encoding='utf-8') as json_file:
        json.dump(json_data, json_file, ensure_ascii=False, indent=4)
    print(f"Результат сохранен в {os.path.abspath(JSON_OUTPUT_PATH)}")

    cleaned_data = clean_pdf_json_structure(json_data["pages"], keep_blocks=False)
    custom_print("clean_pdf_json_structure", cleaned_data, width=180)
