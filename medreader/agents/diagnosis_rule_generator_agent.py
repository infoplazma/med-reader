# agents/diagnosis_rule_generator_agent.py

"""
Agent: DiagnosisRuleGeneratorAgent

Назначение:
- Для каждого диагноза из enrichment-структуры собирает релевантные чанки (по id и/или через semantic-поиск FAISS).
- Строит по ним контекст и с помощью LLM формирует список правил ("rules_determining_diagnosis").
- Каждое правило — это сочетание допустимых значений признаков ("symptom", "clinical_indicator", "lab_result" — КАК ОНИ есть в symptoms), только из источника (без фантазии).
- К каждому правилу прилагается estimate: вероятность и объяснение, вероятность иногда может быть ниже 0.7 ("диагноз под вопросом").
"""

import json
from typing import List, Dict, Any, Optional, Set

from jinja2 import Environment, FileSystemLoader, Template
from tqdm import tqdm

from medreader.agents.base_agent import BaseAgent
from medreader.utils.json_response import clean_json_response
from medreader.utils.openai_utils import LLMInterface
from medreader.toolkit.agentic_toolkit import AgenticToolkit


class DiagnosisRuleGeneratorAgent(BaseAgent):
    """
    Agent for generating diagnosis rules strictly from context and known features.
    """

    def __init__(
            self,
            llm: LLMInterface,
            toolkit: AgenticToolkit,
            prompt_templates_dir: str = "../toolkit/prompt_templates",
            template_file: str = "diagnosis_rules.j2",
            name: str = "DiagnosisRuleGeneratorAgent"
    ):
        super().__init__(name)
        self.llm = llm
        self.toolkit = toolkit
        self.prompt_env = Environment(loader=FileSystemLoader(prompt_templates_dir))
        self.prompt_template: Template = self.prompt_env.get_template(template_file)
        self.input_max_tokens = 15000  # default, можно выставить как в AccompanyingSymptomsAgent
        self.output_max_tokens = 900

    def run(
            self,
            diagnoses: List[Dict[str, Any]],
            faiss_top_k: int = 10,
            mongo_chunks: Optional[List[Dict[str, Any]]] = None,
            use_faiss: bool = True,
            features_field: str = "accompanying_symptoms"
    ) -> List[Dict[str, Any]]:
        """
        Для каждого диагноза добавляет поле "rules_determining_diagnosis".
        :param diagnoses: List[Dict] — должен содержать хотя бы diagnosis_description, idx, accompanying_symptoms.
        :param faiss_top_k: сколько FAISS-соседей для контекста
        :param mongo_chunks: если чанки уже в памяти
        :param use_faiss: подключать ли semantic-поиск
        :param features_field: имя поля, где лежит список признаков
        :return: обновленный diagnoses (List[Dict]) с rules_determining_diagnosis для каждого entry
        """
        self.reset_trace()

        with tqdm(diagnoses, desc="Diagnosis rule generation") as pbar:
            for entry in pbar:
                diag_name = entry.get("diagnosis_description", "")
                chunk_ids: Set[str] = set(str(cid) for cid in entry.get("idx", []))

                # Semantic (FAISS) search — строго как в AccompanyingSymptomsAgent
                if use_faiss:
                    faiss_chunks = self.toolkit.retrieve_chunks(query=diag_name, top_k=faiss_top_k)
                    chunk_ids.update(str(chunk["_id"]) for chunk in faiss_chunks)

                # Collect unique relevant chunks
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
                    entry["rules_determining_diagnosis"] = []
                    self.add_trace("no_chunks", diag_name)
                    continue

                # Список всех известных признаков (symptom/clinical_indicator/lab_result) — извлекаем из accompanying_symptoms (или аналогичного)
                feature_names = []
                for f in entry.get(features_field, []):
                    if isinstance(f, dict) and "symptom" in f:
                        feature_names.append(f["symptom"])
                    elif isinstance(f, dict) and "name" in f:
                        feature_names.append(f["name"])
                    elif isinstance(f, str):
                        feature_names.append(f)
                feature_names = list(sorted(set(feature_names)))

                # Собираем контекст — лимитируем с помощью build_llm_prompt
                full_text = self.toolkit.build_llm_prompt(all_chunks, model=getattr(self.llm, "model", "gpt-4o"),
                                                          max_tokens=self.input_max_tokens)
                pbar.set_postfix_str(
                    f"'{diag_name}': {self.toolkit.count_tokens(full_text, model=getattr(self.llm, 'model', 'gpt-4o'))}")

                # Формируем prompt для LLM — PROMPT СТРОГО требует извлекать только то, что есть в контексте!
                prompt = self.prompt_template.render(
                    diagnosis=diag_name,
                    context=full_text,
                    feature_names_list=feature_names
                )
                try:
                    raw_response = self.llm.call(prompt=prompt, temperature=0.0, max_tokens=self.output_max_tokens)
                    response = clean_json_response(raw_response["content"])
                    rules = json.loads(response)
                    if not isinstance(rules, list):
                        rules = []
                except Exception as e:
                    rules = []
                    self.add_trace("error", f"Parse error for '{diag_name}': {e}")

                entry["rules_determining_diagnosis"] = rules

        self.add_trace("finish", f"Processed: {len(diagnoses)} diagnoses")
        return diagnoses


# ==== Пример использования (минимальный) ====
if __name__ == "__main__":
    import os
    from dotenv import load_dotenv
    from core.utils import load_json, save_json
    from medreader.models.vector_chunk_index import VectorChunkIndex

    load_dotenv()
    SOURCE = "Easy Paediatrics.pdf"
    DATA_DIR = "../data"
    FAISS_PATH = f"{DATA_DIR}/chunks.index"
    MONGO_URL = "mongodb://localhost:27017"
    DB_NAME = "mydatabase"
    COLLECTION_NAME = "chunks"
    API_KEY = os.getenv("API_KEY_OPENAI")
    MODEL = "gpt-3.5-turbo"  # "gpt-4o" или "gpt-3.5-turbo"
    DIAGNOSES_FILE = SOURCE.replace(".pdf", ".json")
    TEST_DIAGNOSES_FILE = "diagnoses.json"

    faiss_path = os.path.join(DATA_DIR, FAISS_PATH)
    index = VectorChunkIndex(MONGO_URL, DB_NAME, COLLECTION_NAME, faiss_path)
    toolkit = AgenticToolkit(index)
    llm = LLMInterface(api_key=API_KEY, model=MODEL)

    test_diagnoses_path = os.path.join(DATA_DIR, TEST_DIAGNOSES_FILE)
    diagnoses_ = load_json(test_diagnoses_path)  # List[Dict[str, Any]]

    agent = DiagnosisRuleGeneratorAgent(llm, toolkit)
    agent.input_max_tokens = 16000 if MODEL == "gpt-4o" else 13000

    enriched_diagnoses = agent.run(
        diagnoses=diagnoses_,
        faiss_top_k=10,
        use_faiss=True
    )
    save_json(enriched_diagnoses, test_diagnoses_path)
