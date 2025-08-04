import math
import fitz  # PyMuPDF library
from typing import List, Dict, Union, Optional
from pathlib import Path


def get_all_spans(pdf_path: str, page_numbers: Optional[List[int]] = None, max_area: float = 100000) -> List[Dict]:
    """
    Extract text spans from specified PDF pages using PyMuPDF, with universal background color matching.

    Args:
        pdf_path (str): Path to the PDF file.
        page_numbers (Optional[List[int]]): List of human-readable page numbers (1-based indexing).
                                           If None, processes all pages.
        max_area (float): Maximum area for background rectangles to exclude page-wide backgrounds.

    Returns:
        List[Dict]: List of dictionaries with span attributes
                    (text, size, font, color, background_color, bbox, page_number).
    """
    spans = extract_spans_from_pages(pdf_path, page_numbers, max_area)
    return normalize_spans(spans)


def cmyk_to_rgb(c: float, m: float, y: float, k: float) -> List[int]:
    """
    Convert CMYK color values to RGB.

    Args:
        c (float): Cyan component (0.0 to 1.0).
        m (float): Magenta component (0.0 to 1.0).
        y (float): Yellow component (0.0 to 1.0).
        k (float): Black component (0.0 to 1.0).

    Returns:
        List[int]: RGB values as [R, G, B], each in range 0-255.
    """
    r = 255 * (1 - c) * (1 - k)
    g = 255 * (1 - m) * (1 - k)
    b = 255 * (1 - y) * (1 - k)
    return [int(r), int(g), int(b)]


def rgb_to_hex(color: Union[int, List[float], tuple, None], is_background: bool = False) -> str:
    """
    Convert RGB or CMYK color to HEX format (e.g., '#ffffff').

    Args:
        color: RGB/CMYK values as int (packed), list/tuple (0-255 or 0-1 range), or None.
        is_background (bool): If True, defaults to '#FFFFFF' (white) for invalid colors.

    Returns:
        str: HEX color string (e.g., '#000000' or '#FFFFFF' if conversion fails).
    """
    try:
        if color is None:
            return "#FFFFFF" if is_background else "#000000"
        if isinstance(color, int):  # Packed integer
            r = (color >> 16) & 255
            g = (color >> 8) & 255
            b = color & 255
            return f"#{r:02x}{g:02x}{b:02x}"
        if isinstance(color, (list, tuple)):
            if len(color) == 4 and max(color, default=0) <= 1.0:  # CMYK
                r, g, b = cmyk_to_rgb(*color)
                return f"#{r:02x}{g:02x}{b:02x}"
            if len(color) >= 3:
                if is_background and max(color[:3], default=0) <= 1.0:
                    r, g, b = [int(255 * c) for c in color[:3]]
                else:
                    r, g, b = [int(c) for c in color[:3]]
                return f"#{r:02x}{g:02x}{b:02x}"
        raise ValueError(f"Invalid color format: {color}")
    except (TypeError, ValueError):
        return "#FFFFFF" if is_background else "#000000"


def extract_spans_from_pages(
    pdf_path: str,
    page_numbers: Optional[List[int]] = None,
    max_area: float = 100000
) -> List[Dict]:
    """
    Extract text spans from specified PDF pages using PyMuPDF, with universal background color matching.

    Args:
        pdf_path (str): Path to the PDF file.
        page_numbers (Optional[List[int]]): List of human-readable page numbers (1-based indexing).
                                           If None, processes all pages.
        max_area (float): Maximum area for background rectangles to exclude page-wide backgrounds.

    Returns:
        List[Dict]: List of dictionaries with span attributes
                    (text, size, font, color, background_color, bbox, page_number).
    """
    spans: List[Dict] = []

    if not Path(pdf_path).is_file():
        print(f"Error: PDF file '{pdf_path}' not found.")
        return spans

    try:
        doc = fitz.open(pdf_path)

        if page_numbers is None:
            page_numbers = list(range(1, doc.page_count + 1))

        total_pages = len(doc)

        for page_num in page_numbers:
            page_index = page_num - 1
            if page_index < 0 or page_index >= total_pages:
                print(f"Warning: Page {page_num} is out of range (1-{total_pages}). Skipping.")
                continue

            page = doc[page_index]

            # Get graphical elements for background color analysis
            drawings = page.get_drawings()
            background_colors: List[tuple] = []
            for draw in drawings:
                if draw["fill"] and draw["rect"]:
                    fill_color = rgb_to_hex(draw["fill"], is_background=True)
                    area = draw["rect"].width * draw["rect"].height
                    if area < max_area:
                        background_colors.append((draw["rect"], fill_color, area))

            text_dict = page.get_text("dict")
            # Для сортировки блоков как они появляются на странице page.get_text("dict")
            sorted_blocks = sorted(text_dict.get("blocks", []),
                                        key=lambda block: (block["bbox"][1], block["bbox"][0]))

            for block in sorted_blocks:
                if block.get("type") != 0:
                    continue

                for line in block.get("lines", []):
                    # Пропуск вертикального режима письма
                    if line['wmode'] == 1:
                        continue

                    for span in line.get("spans", []):
                        text = span.get("text", "").strip()
                        if not text:
                            continue

                        size = span.get("size", 12.0)
                        font = span.get("font", "Unknown")

                        # Get text color
                        raw_color = span.get("color")
                        color = raw_color if raw_color is not None else [0, 0, 0]
                        color_hex = rgb_to_hex(color, is_background=False)

                        # Use span fill if available
                        raw_fill = span.get("fill")
                        background_color = raw_fill if raw_fill is not None else None
                        background_color_hex = rgb_to_hex(background_color, is_background=True) if background_color else None

                        # Find background from drawings if no span fill
                        if background_color_hex is None:
                            bbox = span.get("bbox", [0, 0, 0, 0])
                            span_rect = fitz.Rect(bbox)
                            best_y_distance = float('inf')
                            best_area = float('inf')
                            matched_background = "#FFFFFF"

                            intersecting_rects = []
                            for draw_rect, fill_color, area in background_colors:
                                if span_rect in draw_rect:
                                    y_distance = min(
                                        abs(span_rect.y0 - draw_rect.y0),
                                        abs(span_rect.y1 - draw_rect.y1)
                                    )
                                    intersecting_rects.append((draw_rect, fill_color, area, y_distance))
                                    # Choose based on y_distance, use area as tiebreaker for close distances
                                    if y_distance < best_y_distance or (abs(y_distance - best_y_distance) < 1.0 and area > best_area):
                                        matched_background = fill_color
                                        best_y_distance = y_distance
                                        best_area = area

                            background_color_hex = matched_background

                        span_dict = {
                            "text": text,
                            "size": size,
                            "font": font,
                            "color": color_hex,
                            "background_color": background_color_hex,
                            "bbox": list(bbox),
                            "page_number": page_num
                        }

                        spans.append(span_dict)

        doc.close()

    except Exception as e:
        print(f"Error processing PDF: {e}")

    return spans


def normalize_spans(
    spans: List[Dict],
    rel_tol: float = 1e-3,
    y_threshold_multiplier: float = 2.0,
    ignore_background: bool = False
) -> List[Dict]:
    """
    Normalize a list of text spans by merging consecutive spans that likely represent
    a single logical text block (e.g., a paragraph split by line breaks).
    Rounds the 'size' attribute to two decimal places in the output.
    Includes background_color in merge conditions unless ignored.

    Args:
        spans (List[Dict]): List of span dictionaries, each containing:
                           text, size, font, color, background_color, bbox, page_number.
        rel_tol (float): Relative tolerance for comparing x0 coordinates.
        y_threshold_multiplier (float): Multiplier for font size to determine max y0 difference
                                       for merging (default 2.0 to allow larger line spacing).
        ignore_background (bool): If True, ignores background_color in merge conditions.

    Returns:
        List[Dict]: Normalized list of spans with merged text blocks and rounded 'size'.
    """
    if not spans:
        return []

    normalized_spans: List[Dict] = []
    i = 0

    while i < len(spans):
        current_span = spans[i]
        merged_text = [current_span["text"]]
        merged_bbox = list(current_span["bbox"])
        i += 1

        while i < len(spans):
            next_span = spans[i]
            can_merge = (
                current_span["size"] == next_span["size"] and
                current_span["font"] == next_span["font"] and
                current_span["color"] == next_span["color"] and
                (ignore_background or current_span["background_color"] == next_span["background_color"]) and
                current_span["page_number"] == next_span["page_number"] and
                math.isclose(current_span["bbox"][0], next_span["bbox"][0], rel_tol=rel_tol) and
                abs(next_span["bbox"][1] - merged_bbox[1]) < y_threshold_multiplier * current_span["size"]
            )

            if not can_merge:
                if (
                    current_span["size"] == next_span["size"] and
                    current_span["font"] == next_span["font"] and
                    current_span["color"] == next_span["color"] and
                    (ignore_background or current_span["background_color"] == next_span["background_color"]) and
                    current_span["page_number"] == next_span["page_number"] and
                    abs(next_span["bbox"][1] - merged_bbox[3]) < y_threshold_multiplier * current_span["size"] and
                    abs(next_span["bbox"][0] - merged_bbox[0]) < 100.0
                ):
                    can_merge = True

            if can_merge:
                merged_text.append(next_span["text"])
                merged_bbox = [
                    min(merged_bbox[0], next_span["bbox"][0]),
                    min(merged_bbox[1], next_span["bbox"][1]),
                    max(merged_bbox[2], next_span["bbox"][2]),
                    max(merged_bbox[3], next_span["bbox"][3])
                ]
                i += 1
            else:
                break

        merged_span = {
            "text": " ".join(merged_text),
            "size": round(current_span["size"], 2),
            "font": current_span["font"],
            "color": current_span["color"],
            "background_color": current_span["background_color"],
            "page_number": current_span["page_number"],
            "bbox": merged_bbox
        }
        normalized_spans.append(merged_span)

    return normalized_spans


if __name__ == "__main__":
    import os
    from core.utils import custom_print, load_json, save_json, create_local_logger

    BOOKS_DIR = "../../data/books/en_ext"
    SPANS_DIR = "../../tests/data/spans"

    PDF_FILE = "Guide-to-Common-Childhood-Infections-2023_Final-Approved.pdf"
    # PDF_FILE = "Easy Paediatrics.pdf"
    # PDF_FILE = "Manual_of_childhood_infections.pdf"

    pdf_path = os.path.join(BOOKS_DIR, PDF_FILE)
    spans = get_all_spans(pdf_path)  # , page_numbers=[170]

    # Вывод первых 5 спанов для проверки
    for span in spans[:30]:
        print(span)

    spans_path = os.path.join(SPANS_DIR, PDF_FILE.replace(".pdf", "_spans.json"))
    logger = create_local_logger()
    save_json(spans, spans_path, logger)
