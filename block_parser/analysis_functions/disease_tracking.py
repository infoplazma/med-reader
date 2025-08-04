import json
import re
from typing import List, Dict, Optional
from llama_cpp import Llama
from json_repair import repair_json


def track_disease_context(
    current_text: str,
    previous_disease: str,
    llm: Llama,
    previous_summaries: List[str]
) -> Dict[str, Optional[object]]:
    """
    Анализирует, продолжается ли описание previous_disease в текущем тексте.
    Использует резюме двух предыдущих страниц (если есть) + текущую страницу.
    """

    # Подготовка входного текста
    context_summary = "\n".join(
        [f"- Previous context {i+1}: {summary}" for i, summary in enumerate(previous_summaries)]
    )

    # Основной prompt
    prompt = f"""
You are a medical content analyzer working with sequential textbook pages.

Below is a summary of the prior pages and the full current page text.
Determine whether the current text continues the topic on "{previous_disease}" 
(including subtypes like "bacterial meningitis", "viral meningitis", etc.).

If it is a continuation, respond in this JSON format:
{{
  "linked": true,
  "cutoff_pos": <character index>,
  "new_disease": null,
  "disease": "{previous_disease}"
}}

If it starts describing a new disease, respond like this:
{{
  "linked": false,
  "cutoff_pos": <character index>,
  "new_disease": {{
    "disease": "<new disease name>",
    "start_pos": <start index>,
    "end_pos": <end index>,
    "confidence": <float between 0.0 and 1.0>
  }},
  "disease": "<new disease name>"
}}

{context_summary}

CURRENT PAGE TEXT:
{current_text}
""".strip()

    try:
        llm.reset()
        response = llm(prompt=prompt, max_tokens=512)
        raw_output = response["choices"][0]["text"].strip()

        # Пробуем сначала найти и распарсить JSON вручную
        json_match = re.search(r"\{\s*\"linked\".*?\}", raw_output, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except json.JSONDecodeError:
                return json.loads(repair_json(json_match.group(0)))

        # Если не нашлось — пробуем весь вывод обработать
        return json.loads(repair_json(raw_output))

    except Exception as e:
        return {
            "error": str(e),
            "raw_response": raw_output if 'raw_output' in locals() else "No response"
        }


if __name__ == "__main__":
    import os
    from pprint import pprint
    from block_parser.chunking import PageChunkIndexer

    MODELS_DIR = r"C:/Users/Dream Machines/.lmstudio/models"
    LLAMA_MODEL_PATH = os.path.join(MODELS_DIR, r"QuantFactory/Llama3-Med42-8B-GGUF/Llama3-Med42-8B.Q3_K_S.gguf")
    INDEX_PATH = "../faiss_db/paeds_full"

    PAGES = [89, 90, 91, 92, 93]

    print("Indexer loading...")
    indexer = PageChunkIndexer(faiss_index_path=INDEX_PATH)
    print("Llama loading...")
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
        # results = extract_diseases_from_text(text, LLAMA_MODEL_PATH)
        # for disease in results:
        #     if "error" in disease:
        #         print(f"Error: {disease['error']}")
        #         print("repaired_json:")
        #         pprint(disease["repaired_json"], width=160)
        #         print("raw:")
        #         pprint(disease["raw"], width=160)
        #     else:
        #         print(disease)

        results = track_disease_context(text, LLAMA_MODEL_PATH)
        pprint(results, width=160)