import re
import json
from typing import Dict
from llama_cpp import Llama
from json_repair import repair_json


def identify_primary_disease(text: str, llm: Llama) -> Dict:
    prompt = f"""
    You are a medical expert and language model assistant.

    You will be given a page from a pediatric clinical textbook. Your task is to identify **exactly one** primary disease or disorder that is the main topic described in the text.

    ❗ Even if multiple conditions are mentioned, choose only the one that is described in most detail and is the main focus of the page.

    Return your result strictly in this JSON format, on a single line:

    {{
      "disease": "<name of disease>",
      "start_pos": <character index where the disease is first mentioned>,
      "end_pos": <character index where it ends>,
      "confidence": <float between 0.0 and 1.0>
    }}

    Do not include any explanations or surrounding text. Only respond with the JSON object.

    TEXT:
    {text}
    """.strip()

    try:
        llm.reset()
        response = llm(prompt=prompt, max_tokens=512)
        result_text = response["choices"][0]["text"]

        # Попробуем найти JSON-блок вручную
        json_match = re.search(r"\{\s*\"disease\".*?\}", result_text, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(0).strip())
        else:
            return {
                "error": "No JSON block found in output",
                "raw_response": result_text.strip(),
                "repaired_json": repair_json(result_text)
            }

    except Exception as e:
        return {
            "error": str(e),
            "raw_response": response["choices"][0]["text"] if "choices" in response else "No response"
        }


if __name__ == "__main__":
    import os
    from pprint import pprint
    from block_parser.chunking import PageChunkIndexer

    MODELS_DIR = r"C:/Users/Dream Machines/.lmstudio/models"
    LLAMA_MODEL_PATH = os.path.join(MODELS_DIR, r"QuantFactory/Llama3-Med42-8B-GGUF/Llama3-Med42-8B.Q3_K_S.gguf")
    INDEX_PATH = "../faiss_db/paeds_full"

    PAGES = [89, 90, 91, 92, 93]

    indexer = PageChunkIndexer(faiss_index_path=INDEX_PATH)
    llama_model = Llama(
        model_path=LLAMA_MODEL_PATH,
        n_ctx=4096,
        n_threads=8,
        n_gpu_layers=1,
        verbose=False
    )

    print(f"\n📄 Все чанки со страниц {PAGES}")
    for meta in indexer.filter_by_pages(PAGES):
        page_number = meta['page']
        text = meta['text']
        print(f"\nPage: {page_number}...")
        print("-" * 160)
        pprint(text, width=160)
        print("-" * 160)
        results = identify_primary_disease(text, llama_model)
        pprint(results, width=160)
