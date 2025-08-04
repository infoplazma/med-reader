import re
import json
from typing import List, Dict, Optional
from llama_cpp import Llama
from json_repair import repair_json


def identify_primary_diseases(text: str, llm: Llama) -> List[Dict[str, Optional[object]]]:
    """
    Извлекает все основные заболевания, описанные в тексте страницы.
    Возвращает список объектов с:
    - названием заболевания
    - позицией начала и конца описания (в индексах секций)
    - уверенностью
    """

    prompt = f"""
    You are a medical data extraction model working with textbook pages.

    Each section in the text starts with a heading like:

    [0] DISEASE NAME:
    <description about symptoms, cause, treatment, etc.>

    Your task is:
    - Read all sections.
    - Return only the diseases that are described in **clinical detail**.
    - Ignore brief mentions or examples.
    - Use only the section heading as the disease name.

    Return the result as a JSON array of objects like this:

    [
      {{
        "disease": "LYME DISEASE",
        "confidence": 0.95
      }},
      {{
        "disease": "CAT SCRATCH DISEASE",
        "confidence": 0.97
      }}
    ]

    Do not return anything else. Do not include indices, positions, or fictional diseases. Do not return an empty array unless nothing is described in detail.

    TEXT:
    {text}
    """.strip()

    try:
        response = llm(prompt=prompt, max_tokens=1024)
        raw = response["choices"][0]["text"].strip()

        json_match = re.search(r"\[\s*\{.*?\}\s*\]", raw, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(0))

        repaired = repair_json(raw)
        return json.loads(repaired)

    except Exception as e:
        return [{"error": str(e), "raw_response": raw if "raw" in locals() else "No response"}]


if __name__ == "__main__":
    import os
    from core.utils import custom_print
    from block_parser.pdf_structure_text import structure_text, clean_pdf_json_structure

    DIR = "../../data/books/en_ext"
    PDF_FILE = "Easy Paediatrics.pdf"
    pdf_path = os.path.join(DIR, PDF_FILE)  # Replace with actual PDF path

    MODELS_DIR = r"C:/Users/Dream Machines/.lmstudio/models"
    LLAMA_MODEL_PATH = os.path.join(MODELS_DIR, r"QuantFactory/Llama3-Med42-8B-GGUF/Llama3-Med42-8B.Q3_K_S.gguf")

    PAGES = list(range(87, 107))
    WIDTH = 160

    print("Loading model...")
    llama_model = Llama(
        model_path=LLAMA_MODEL_PATH,
        n_ctx=8192,
        n_threads=8,
        n_gpu_layers=1,
        verbose=False
    )
    result = structure_text(pdf_path, PAGES)
    json_data = json.loads(result)
    filtered_json_data = clean_pdf_json_structure(json_data['pages'])
    for filtered_page in filtered_json_data:
        llama_model.reset()
        page_number = filtered_page['page_number']
        text = filtered_page['llm_text']
        print(f"Filtered page: {page_number}...")
        custom_print("llm text:", text, width=WIDTH)
        primary_result = identify_primary_diseases(text, llama_model)
        custom_print("Found primary diseases:", primary_result, width=WIDTH, is_line=False)
        print("="*WIDTH)
