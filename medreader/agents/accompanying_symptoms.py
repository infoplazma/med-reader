# accompanying_symptoms.py

"""
Agent: AccompanyingSymptomsAgent

Назначение:
- Для каждого диагноза (Dict) из enrichment-структуры (List[Dict[str, Any]]) собирает релевантные чанки
  (по id из idx и/или через semantic-поиск FAISS).
- Через LLM извлекает ключевые сопровождающие симптомы: symptom, order, symptom_weight, explanation.
- Добавляет поле "accompanying_symptoms" в каждый диагноз.
- Максимально универсально для пайплайна enrichment/knowledge augmentation.
"""

import json
from typing import List, Dict, Any, Optional, Set

from jinja2 import Environment, FileSystemLoader, Template
from tqdm import tqdm

from medreader.agents.base_agent import BaseAgent
from medreader.utils.json_response import clean_json_response
from medreader.utils.openai_utils import LLMInterface
from medreader.toolkit.agentic_toolkit import AgenticToolkit


class AccompanyingSymptomsAgent(BaseAgent):
    """
    Agent for enriching each diagnosis with its main accompanying symptoms.
    Finds relevant chunks by id and FAISS, deduplicates, sends context to LLM, parses structured JSON result.
    """

    def __init__(
        self,
        llm: LLMInterface,
        toolkit: AgenticToolkit,
        prompt_templates_dir: str = "../toolkit/prompt_templates",
        template_file: str = "accompanying_symptoms.j2",
        name: str = "AccompanyingSymptomsAgent"
    ):
        """
        :param llm: LLMInterface для генерации симптомов
        :param toolkit: AgenticToolkit для поиска чанков по тексту/идентификатору
        :param prompt_templates_dir: Директория для jinja2 шаблонов
        :param template_file: Шаблон для промпта (j2)
        :param name: Название агента для трейсинга/логов
        """
        super().__init__(name)
        self.llm = llm
        self.toolkit = toolkit
        self.prompt_env = Environment(loader=FileSystemLoader(prompt_templates_dir))
        self.prompt_template: Template = self.prompt_env.get_template(template_file)

    def run(
        self,
        diagnoses: List[Dict[str, Any]],
        top_n: int = 10,
        faiss_top_k: int = 10,
        mongo_chunks: Optional[List[Dict[str, Any]]] = None,
        use_faiss: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Обогащает каждый diagnosis новым полем "accompanying_symptoms".

        :param diagnoses: List[Dict] (должен содержать хотя бы diagnosis_description, idx)
        :param top_n: макс. симптомов в ответе LLM
        :param faiss_top_k: сколько искать faiss-соседей по diagnosis_description
        :param mongo_chunks: если чанки заранее в памяти (ускоряет)
        :param use_faiss: подключать ли semantic-поиск
        :return: Обновлённый diagnoses (List[Dict]) с accompanying_symptoms для каждого entry
        """
        self.reset_trace()

        with tqdm(diagnoses, desc="Accompanying symptoms") as pbar:
            for entry in pbar:
                diag_name = entry.get("diagnosis_description", "")
                chunk_ids: Set[str] = set(str(cid) for cid in entry.get("idx", []))

                # Semantic (FAISS) search
                if use_faiss:
                    faiss_chunks = self.toolkit.retrieve_chunks(query=diag_name, top_k=faiss_top_k)
                    chunk_ids.update(str(chunk["_id"]) for chunk in faiss_chunks)

                # Collect unique relevant chunks (deduplicated)
                all_chunks = []
                seen_ids = set()
                if mongo_chunks:
                    for chunk in mongo_chunks:
                        cid = str(chunk.get("_id") or chunk.get("id"))
                        if cid in chunk_ids and cid not in seen_ids:
                            all_chunks.append(chunk)
                            seen_ids.add(cid)
                else:
                    for cid in chunk_ids:
                        chunk = self.toolkit.get_chunk_by_id(cid)
                        if chunk:
                            all_chunks.append(chunk)

                chunk_texts = [chunk.get("text", "") for chunk in all_chunks if chunk.get("text")]
                if not chunk_texts:
                    entry["accompanying_symptoms"] = []
                    self.add_trace("no_chunks", diag_name)
                    continue

                # Prompt for LLM
                full_text = self.toolkit.build_llm_prompt(all_chunks, model=self.llm.model, max_tokens=self.input_max_tokens)

                pbar.set_postfix_str(f"'{diag_name}': {self.toolkit.count_tokens(full_text, model=self.llm.model)}")
                prompt = self.prompt_template.render(
                    diagnosis=diag_name,
                    context=full_text,
                    top_n=top_n
                )
                raw_response = self.llm.call(prompt=prompt, temperature=0.2, max_tokens=self.output_max_tokens)
                response = clean_json_response(raw_response["content"])
                try:
                    symptoms = json.loads(response)
                    if not isinstance(symptoms, list):
                        symptoms = []
                except Exception as e:
                    symptoms = []
                    self.add_trace("error", f"Parse error for '{diag_name}': {e}")

                entry["accompanying_symptoms"] = symptoms

        self.add_trace("finish", f"Processed: {len(diagnoses)} diagnoses")
        return diagnoses


# ==== Пример использования ====
if __name__ == "__main__":
    import os
    from dotenv import load_dotenv
    from core.utils import load_json, save_json
    from medreader.models.vector_chunk_index import VectorChunkIndex
    from medreader.agents.diagnosis_filter_agent import DiagnosisFilterAgent

    load_dotenv()
    SOURCE = "Easy Paediatrics.pdf"

    API_KEY = os.getenv("API_KEY_OPENAI")
    MODEL = "gpt-3.5-turbo"  # "gpt-4o" или "gpt-3.5-turbo"
    DATA_DIR = "../data"
    FAISS_PATH = f"{DATA_DIR}/chunks.index"
    MONGO_URL = "mongodb://localhost:27017"
    DB_NAME = "mydatabase"
    COLLECTION_NAME = "chunks"
    DIAGNOSES_FILE = SOURCE.replace(".pdf", ".json")
    TEST_DIAGNOSES_FILE = "diagnoses.json"

    faiss_path = os.path.join(DATA_DIR, FAISS_PATH)
    index = VectorChunkIndex(MONGO_URL, DB_NAME, COLLECTION_NAME, faiss_path)
    toolkit = AgenticToolkit(index)
    llm = LLMInterface(api_key=API_KEY, model=MODEL)

    # Загрузка enrichment-структуры из предыдущего этапа пайплайна
    diagnoses_path = os.path.join(DATA_DIR, DIAGNOSES_FILE)
    diagnoses_ = load_json(diagnoses_path)  # List[Dict[str, Any]]

    filter_agent = DiagnosisFilterAgent()
    diagnoses_ = filter_agent.run(diagnoses_, fields=["diagnosis_code"], n_len=50)

    print(f"origen diagnoses length:{len(diagnoses_)}")

    agent = AccompanyingSymptomsAgent(llm, toolkit)
    if MODEL == "gpt-3.5-turbo":
        agent.input_max_tokens = 13000
    elif MODEL == "gpt-4o":
        agent.input_max_tokens = 16000

    enriched_diagnoses = agent.run(
        diagnoses=diagnoses_,
        top_n=10,
        faiss_top_k=10,
        use_faiss=True
    )
    enriched_diagnoses = filter_agent.run(enriched_diagnoses, fields=["accompanying_symptoms"])
    print(f"enriched diagnoses length:{len(enriched_diagnoses)}")
    test_diagnoses_path = os.path.join(DATA_DIR, TEST_DIAGNOSES_FILE)
    save_json(enriched_diagnoses, test_diagnoses_path)
