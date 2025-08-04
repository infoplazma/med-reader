import json
import fitz  # PyMuPDF
import nltk
from nltk.tokenize import sent_tokenize
from llama_cpp import Llama
from typing import List, Dict, Any

# Ensure NLTK data is downloaded
nltk.download('punkt', quiet=True)


def clean_text(text: str) -> str:
    """Clean text by removing extra spaces and newlines."""
    return ' '.join(text.split()).strip()


def load_model(model_path: str) -> Llama:
    """Load the Llama3-Med42-8B model."""
    try:
        return Llama(model_path, n_ctx=8192, n_threads=8, verbose=False)
    except Exception as e:
        raise RuntimeError(f"Failed to load model: {str(e)}")


def analyze_text_with_llm(model: Llama, text: str, page_num: int) -> Dict[str, Any]:
    """Analyze text with Llama3-Med42-8B to identify up to three diseases."""
    prompt = f"""
You are a medical expert. Given the medical text from page {page_num}, identify up to three diseases discussed and provide the exact text fragment where each disease is described. Return the result in JSON format as a list of objects:
[
    {{
        "disease": "<disease_name>",
        "fragment": "<text_fragment>",
        "start_pos": <start_position>,
        "end_pos": <end_position>
    }}
]
If no diseases are identified, return an empty list [] with a message in a separate field.

Text:
{clean_text(text)[:1500]}  # Limit to avoid context overflow
"""

    try:
        response = model(prompt, max_tokens=700, temperature=0.3, stop=["```"])
        result_text = response['choices'][0]['text'].strip()

        # Parse response
        try:
            result = json.loads(result_text)
            if not isinstance(result, list):
                return {"diseases": [], "message": "Invalid response format"}
        except json.JSONDecodeError:
            return {"diseases": [], "message": "Failed to parse LLM response"}

        # Refine fragment positions
        for item in result:
            if not isinstance(item, dict) or "disease" not in item or "fragment" not in item:
                continue
            fragment = clean_text(item["fragment"])
            match = text.find(fragment)
            if match != -1:
                item["start_pos"] = match
                item["end_pos"] = match + len(fragment)
            else:
                # Fallback: Search in sentences
                sentences = sent_tokenize(text)
                for sent in sentences:
                    if item["disease"].lower() in sent.lower():
                        sent_start = text.find(sent)
                        item["start_pos"] = sent_start
                        item["end_pos"] = sent_start + len(sent)
                        item["fragment"] = sent
                        break
                else:
                    item["start_pos"] = 0
                    item["end_pos"] = 0
                    item["fragment"] = "Fragment not found"

        return {
            "diseases": result,
            "message": "No diseases identified" if not result else ""
        }
    except Exception as e:
        return {"diseases": [], "message": f"LLM error: {str(e)}"}


def structure_and_analyze_text(pdf_path: str, page_numbers: List[int], model_path: str,
                               font_size_threshold: float = 12.0) -> str:
    """Structure text from PDF and analyze with Llama3-Med42-8B for multiple diseases."""
    result = []
    try:
        model = load_model(model_path)
    except RuntimeError as e:
        return json.dumps({
            "pages": [{
                "page_number": None,
                "status": f"error: {str(e)}",
                "text": "",
                "blocks": [],
                "page_dimensions": [0, 0],
                "metadata": {"block_count": 0, "text_length": 0},
                "llm_analysis": {"diseases": [], "message": str(e)}
            }]
        }, indent=2, ensure_ascii=False)

    try:
        # Open PDF
        doc = fitz.open(pdf_path)
        max_pages = doc.page_count

        for page_num in page_numbers:
            page_index = page_num - 1
            if 0 <= page_index < max_pages:
                # Load page
                page = doc.load_page(page_index)
                page_text = ""
                blocks = []

                # Extract structured text
                text_dict = page.get_text("dict")

                # Process blocks
                for block in text_dict.get("blocks", []):
                    if block["type"] != 0:  # Skip non-text blocks
                        continue
                    block_text = ""
                    block_lines = []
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
                                    "bbox": span["bbox"]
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
                        block_type = "Heading" if max_font_size >= font_size_threshold else "Paragraph"

                        # Split into sentences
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

                # Analyze with LLM
                llm_result = analyze_text_with_llm(model, page_text, page_num)

                result.append({
                    "page_number": page_num,
                    "status": "success",
                    "text": page_text,
                    "blocks": blocks,
                    "page_dimensions": [page.rect.width, page.rect.height],
                    "metadata": {
                        "block_count": len(blocks),
                        "text_length": len(page_text)
                    },
                    "llm_analysis": llm_result
                })
            else:
                result.append({
                    "page_number": page_num,
                    "status": f"error: page {page_num} out of range (1-{max_pages})",
                    "text": "",
                    "blocks": [],
                    "page_dimensions": [0, 0],
                    "metadata": {"block_count": 0, "text_length": 0},
                    "llm_analysis": {"diseases": [], "message": "Page out of range"}
                })

        doc.close()

    except Exception as e:
        result.append({
            "page_number": None,
            "status": f"error: {str(e)}",
            "text": "",
            "blocks": [],
            "page_dimensions": [0, 0],
            "metadata": {"block_count": 0, "text_length": 0},
            "llm_analysis": {"diseases": [], "message": f"Error: {str(e)}"}
        })

    return json.dumps({"pages": result}, indent=2, ensure_ascii=False)


# Example usage
if __name__ == "__main__":
    import os

    DIR = "../data/books/en_ext"
    PDF_FILE = "Easy Paediatrics.pdf"
    pdf_path = os.path.join(DIR, PDF_FILE)  # Replace with actual PDF path

    MODELS_DIR = r"C:/Users/Dream Machines/.lmstudio/models"
    model_path = os.path.join(MODELS_DIR, r"QuantFactory/Llama3-Med42-8B-GGUF/Llama3-Med42-8B.Q3_K_S.gguf")
    PAGES = [104, 105]
    result = structure_and_analyze_text(pdf_path, PAGES, model_path)
    print(result)
