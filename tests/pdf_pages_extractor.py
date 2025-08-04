import json
import fitz  # PyMuPDF


def extract_text_from_pages(pdf_path, page_numbers):
    """Extract text from specified pages of a PDF using PyMuPDF."""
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
                # Extract text
                text = page.get_text("text") or ""
                result.append({
                    "page_number": page_num,
                    "text": text.strip(),
                    "status": "success"
                })
            else:
                result.append({
                    "page_number": page_num,
                    "text": "",
                    "status": f"error: page {page_num} is out of range (1-{max_pages})"
                })

        # Close the document
        doc.close()

    except Exception as e:
        # Handle file errors (e.g., file not found, corrupted PDF)
        result.append({
            "page_number": None,
            "text": "",
            "status": f"error: {str(e)}"
        })

    return json.dumps({"pages": result}, indent=2, ensure_ascii=False)


# Example usage
if __name__ == "__main__":
    import os

    DIR = "../data/books/en_ext"
    PDF_FILE = "Easy Paediatrics.pdf"
    pdf_path = os.path.join(DIR, PDF_FILE)  # Replace with actual PDF path

    PAGES = [104, 105]
    result = extract_text_from_pages(pdf_path, PAGES)
    print(result)
