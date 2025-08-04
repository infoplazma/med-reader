import json
import fitz  # PyMuPDF


def extract_structured_text(pdf_path, page_numbers):
    """Extract structured text from specified pages of a PDF using PyMuPDF."""
    result = []

    try:
        # Open the PDF file
        doc = fitz.open(pdf_path)

        # Validate page numbers
        max_pages = doc.page_count
        for page_num in page_numbers:
            # PyMuPDF uses 0-based indexing, but input is 1-based
            page_index = page_num - 1
            if 0 <= page_index < max_pages:
                # Load the page
                page = doc.load_page(page_index)

                # Extract structured text as dictionary
                text_dict = page.get_text("dict")

                # Process blocks
                blocks = []
                for block in text_dict.get("blocks", []):
                    if block["type"] == 0:  # Text block (ignore images)
                        block_data = {
                            "bbox": block["bbox"],  # (x0, y0, x1, y1)
                            "lines": []
                        }
                        for line in block.get("lines", []):
                            line_text = ""
                            spans = []
                            for span in line.get("spans", []):
                                line_text += span["text"]
                                spans.append({
                                    "text": span["text"],
                                    "font": span["font"],
                                    "size": span["size"],
                                    "bbox": span["bbox"]
                                })
                            block_data["lines"].append({
                                "text": line_text.strip(),
                                "bbox": line["bbox"],
                                "spans": spans
                            })
                        blocks.append(block_data)

                result.append({
                    "page_number": page_num,
                    "status": "success",
                    "blocks": blocks,
                    "page_dimensions": [page.rect.width, page.rect.height]
                })
            else:
                result.append({
                    "page_number": page_num,
                    "status": f"error: page {page_num} is out of range (1-{max_pages})",
                    "blocks": [],
                    "page_dimensions": [0, 0]
                })

        # Close the document
        doc.close()

    except Exception as e:
        # Handle file errors
        result.append({
            "page_number": None,
            "status": f"error: {str(e)}",
            "blocks": [],
            "page_dimensions": [0, 0]
        })

    return json.dumps({"pages": result}, indent=2, ensure_ascii=False)


# Example usage
if __name__ == "__main__":
    import os

    DIR = "../data/books/en_ext"
    PDF_FILE = "Easy Paediatrics.pdf"
    pdf_path = os.path.join(DIR, PDF_FILE)  # Replace with actual PDF path

    PAGES = [104, 105]
    result = extract_structured_text(pdf_path, PAGES)
    print(result)
