import os
import json
from json_repair import repair_json
import uuid
from typing import List, Dict, Optional
from llama_cpp import Llama

MODELS_DIR = r"C:/Users/Dream Machines/.lmstudio/models"
LLAMA_MODEL_PATH = os.path.join(MODELS_DIR, r"QuantFactory/Llama3-Med42-8B-GGUF/Llama3-Med42-8B.Q3_K_S.gguf")

DEBUG_RESPONSES_DIR = "./debug_responses"
os.makedirs(DEBUG_RESPONSES_DIR, exist_ok=True)


class ClinicalEntityGraphBuilder:
    def __init__(self, model_path: str):
        print(f"🧠 Loading model...'{model_path}'")
        self.llm = Llama(
            model_path=model_path,
            n_ctx=8192,
            n_threads=8,
            n_gpu_layers=1,  # set >0 if using GPU
            verbose=False
        )
        self.current_disease: Optional[str] = None
        self.current_graph: Dict = {}
        self.graphs: List[Dict] = []

    def get_prompt(self, page_text: str, page_entities: List[Dict]) -> str:
        base = f"""
You are a medical language model specialized in extracting diagnostic relationships from clinical text.

From the provided medical book page, extract:
1. The currently discussed **disease or disorder**.
2. All **relevant clinical entities** (symptoms, findings, complications, qualifiers, etc.) that logically **relate to this disease**, and occur **after the disease name but before any new disease starts**.
3. Annotate relevant **relations** between disease and entities (e.g., "accompanied by a symptom", "causes", "associated with", "predisposing factor").
4. If there's any **age-related association**, include it explicitly.
5. If no relevant disease or entities are found, return an empty JSON with the page number.

You will receive already extracted medical entities to help ground your understanding.

### PAGE NUMBER: {self.page_number}
### PAGE TEXT:
{page_text}

### EXTRACTED ENTITIES:
{json.dumps(page_entities, indent=2)}

### PREVIOUS GRAPH CONTEXT:
{json.dumps(self.current_graph, indent=2) if self.current_graph else "{}"}

Respond with valid JSON in the format:
{{
  "page": <page_number>,
  "disease": "<main disease term>",
  "sctid": "<SNOMED CT ID>",
  "related_entities": [
    {{
      "term": "<related term>",
      "sctid": "<SNOMED CT ID>",
      "type": "<SYMPTOM, FINDING, etc.>",
      "relation": "<e.g., accompanied by, causes, ...>",
      "attributes": {{
        "age_related": true/false,
        "description": "<any qualifier if present>"
      }}
    }},
    ...
  ]
}}
"""
        return base.strip()

    def run_inference(self, prompt: str) -> dict:
        try:
            context_limit = self.llm.context_params.n_ctx
            prompt_tokens = len(self.llm.tokenize(prompt.encode("utf-8")))
            available_tokens = context_limit - prompt_tokens

            if available_tokens <= 128:
                return {"error": f"Prompt too long: {prompt_tokens} tokens used (limit {context_limit})"}

            max_tokens = max(256, min(1024, available_tokens))

            # 🔁 Streaming генерация
            stream = self.llm(prompt=prompt, max_tokens=max_tokens, stream=True)

            output_parts = []
            for chunk in stream:
                text = chunk["choices"][0]["text"]
                print(text, end="", flush=True)  # По желанию — отладочный вывод
                output_parts.append(text)

            full_output = "".join(output_parts).strip()

            if not full_output:
                return {"error": "Empty response from model (streaming returned nothing)"}

            try:
                return json.loads(full_output)
            except json.JSONDecodeError as e:
                dump_file = os.path.join(DEBUG_RESPONSES_DIR, f"stream_error_{uuid.uuid4().hex[:8]}.txt")
                with open(dump_file, "w", encoding="utf-8") as f:
                    f.write(full_output)
                # return {"error": f"Streaming JSON parse error: {e}", "saved_to": dump_file}
                return repair_json(full_output)

        except Exception as e:
            return {"error": f"Exception during streaming inference: {e}"}

    def process_page(self, page_number: int, page_text: str, page_entities: List[Dict]) -> dict:

        self.page_number = page_number

        print(f"\n🔎 [Page {page_number}] Text length: {len(page_text)} chars")
        print(f"🧾 [Page {page_number}] Entity count: {len(page_entities)}")

        # Усечение по символам (оптимально: 3500–4500)
        if len(page_text) > 4000:
            page_text = page_text[:4000] + "..."

        # Усечение количества сущностей (модель всё равно не обработает 50+ внятно)
        if len(page_entities) > 30:
            page_entities = page_entities[:30]

        prompt = self.get_prompt(page_text, page_entities)
        result = self.run_inference(prompt)

        if "error" in result:
            print(f"❌ Error on page {page_number}: {result['error']}")
            return {"page": page_number, "error": result["error"]}

        if result and "disease" in result:
            disease = result["disease"]

            # Если новое заболевание — закрываем предыдущее
            if disease != self.current_disease:
                if self.current_graph:
                    self.graphs.append(self.current_graph)
                self.current_disease = disease
                self.current_graph = result
            else:
                # Объединяем сущности
                self.current_graph["related_entities"].extend(result.get("related_entities", []))

        elif result.get("related_entities") and self.current_disease:
            self.current_graph["related_entities"].extend(result["related_entities"])

        else:
            # Пустая страница
            return {"page": page_number, "disease": None, "related_entities": []}

        return result

    def finalize(self):
        if self.current_graph:
            self.graphs.append(self.current_graph)

    def save_json(self, path: str):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.graphs, f, indent=2, ensure_ascii=False)
        print(f"✅ Saved JSON to {path}")


# ✅ Пример использования:
if __name__ == "__main__":
    from pprint import pprint
    from chunking import PageChunkIndexer
    from medical_entities_extraction import MedEntitiesExtractor, MODELS, DESCRIPTIONS_FILE, RELATIONSHIPS_FILE
    from entities_saving import PAGES, ENTITIES_DIR

    MODEL = MODELS[0]

    BOOK_DIR = r"../data/books/en_ext"
    FILES = ["Easy Paediatrics.pdf"]
    INDEX_PATH = "./faiss_db/paeds_full"

    indexer = PageChunkIndexer(faiss_index_path=INDEX_PATH)

    if indexer.index is None:
        print("Not found index")
        exit(1)

    extractor = MedEntitiesExtractor(MODEL, DESCRIPTIONS_FILE, RELATIONSHIPS_FILE)
    builder = ClinicalEntityGraphBuilder(model_path=LLAMA_MODEL_PATH)

    print(f"\n📄 Все чанки со страниц {PAGES}")
    for meta in indexer.filter_by_pages(PAGES):
        page_number = meta['page']
        page_text = meta['text']
        print(f"Page: {page_number}...")
        print("-"*160)
        file_path = os.path.join(ENTITIES_DIR, f"page{page_number}.json")
        with open(file_path, 'r', encoding='utf-8') as file:
            page_entities = json.load(file)
        # page_entities = extractor(page_text)

        result = builder.process_page(page_number, page_text, page_entities)
        print(f"📄 Page {page_number} processed: {'ok' if 'error' not in result else 'error'}")
        pprint(result, width=160)
        print("="*160)

    builder.finalize()
    builder.save_json("output/diagnostic_graphs.json")
