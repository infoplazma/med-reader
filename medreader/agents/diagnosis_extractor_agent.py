# agents/diagnosis_extractor_agent.py

"""
Agent: DiagnosisExtractorAgent

Назначение:
- Для каждого чанка вызывает LLM с промптом для извлечения списка диагнозов (только названия!).
- Формирует структуру [{diagnosis_description: ..., source: ..., idx: [...]}, ...], где idx — это список id чанков для диагноза.
- Подходит для построения датасетов, ML/LLM-классификации и последующего расширения структуры данных (ICD-коды, симптомы, и т.д.).
"""

import json
from typing import List, Dict, Set, Optional, Any, Union

from jinja2 import Environment, FileSystemLoader, Template
from tqdm import tqdm

from medreader.toolkit.agentic_toolkit import AgenticToolkit, Chunks
from medreader.utils.openai_utils import LLMInterface
from medreader.agents.base_agent import BaseAgent
from medreader.utils.json_response import clean_json_response
from medreader.utils.chunk_utils import serialize_chunk, filter_chunks_by_id


class DiagnosisExtractorAgent(BaseAgent):
    """
    LLM-агент для массового извлечения диагнозов и их привязки к _id чанков.
    """

    def __init__(
        self,
        toolkit: AgenticToolkit,
        llm: LLMInterface,
        prompt_templates_dir: str = "../toolkit/prompt_templates",
        template_file: str = "diagnosis_extraction.j2",
        name: str = "DiagnosisExtractorAgent"
    ):
        """
        :param toolkit: AgenticToolkit для поиска по базе и управления чанками.
        :param llm: LLMInterface для генерации результатов.
        :param prompt_templates_dir: Каталог с j2 шаблонами.
        :param template_file: Файл-шаблон для промпта.
        :param name: Имя агента (для трейсинга).
        """
        super().__init__(name)
        self.toolkit = toolkit
        self.llm = llm
        self.prompt_env = Environment(loader=FileSystemLoader(prompt_templates_dir))
        self.prompt_template: Template = self.prompt_env.get_template(template_file)

    def run(
        self,
        all_chunks: Chunks,
        source: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Для каждого чанка извлекает диагнозы, агрегирует их по спискам _id,
        сериализует для передачи в дальнейший pipeline.

        :param all_chunks: Список чанков источника.
        :param source: Имя источника (для трейсинга).
        :return: Список словарей [{diagnosis_description: str, source: str, idx: [str, ...]}, ...]
        """
        self.reset_trace()
        self.add_trace("start", f"Source: {source}, Chunks: {len(all_chunks)}")
        diagnoses_map: Dict[str, Set[Union[str, Any]]] = {}

        with tqdm(all_chunks, desc="Processing chunks") as pbar:
            for idx, chunk in enumerate(pbar, 1):
                pbar.set_postfix_str(chunk.get("header", "")[:25])
                header = chunk.get("header", "")
                text = chunk.get("text", "")
                _id = chunk.get("_id") or chunk.get("id")
                if not _id:
                    self.add_trace("error", {"idx": idx, "msg": "No _id in chunk", "header": header})
                    continue
                prompt = self.prompt_template.render(
                    header=header,
                    text=text,
                    source=source or "Unknown Source"
                )
                raw_response = self.llm.call(prompt=prompt, temperature=0.1, max_tokens=700)
                response = clean_json_response(raw_response["content"])
                try:
                    result = json.loads(response)
                    if isinstance(result, list):
                        for diagnosis in result:
                            if isinstance(diagnosis, str) and diagnosis.strip():
                                diagnoses_map.setdefault(diagnosis.strip(), set()).add(str(_id))
                except Exception as e:
                    self.add_trace("error", {
                        "chunk_idx": idx,
                        "header": header,
                        "exception": str(e),
                        "response": response
                    })

        # Преобразуем set к list (для сериализации и передачи дальше)
        diagnoses_map = {diag: sorted(list(ids), key=str) for diag, ids in diagnoses_map.items()}

        # Сериализация спец-типов для json
        diagnoses_map = serialize_chunk(diagnoses_map)
        diagnoses = [
            {
                "source": source,
                "diagnosis_description": diagnosis,
                "idx": idx
            }
            for diagnosis, idx in diagnoses_map.items()
        ]
        self.add_trace("finish", f"Diagnoses found: {len(diagnoses_map)}")
        return diagnoses


# ==== Пример использования ====
if __name__ == "__main__":
    import os
    from pprint import pprint

    from dotenv import load_dotenv
    from core.utils import load_json, save_json
    from medreader.models.vector_chunk_index import VectorChunkIndex

    load_dotenv()
    SOURCE = "Easy Paediatrics.pdf"

    API_KEY = os.getenv("API_KEY_OPENAI")
    MODEL = "gpt-3.5-turbo"  # "gpt-4o" или "gpt-3.5-turbo"

    DATA_DIR = "../data"
    MONGO_URL = "mongodb://localhost:27017"
    DB_NAME = "mydatabase"
    COLLECTION_NAME = "chunks"
    FAISS_PATH = "chunks.index"
    MARKED_CHUNKS_FILE = "marked_chunks.json"
    DIAGNOSES_FILE = SOURCE.replace(".pdf", ".json")

    faiss_path = os.path.join(DATA_DIR, FAISS_PATH)
    index = VectorChunkIndex(MONGO_URL, DB_NAME, COLLECTION_NAME, faiss_path)
    toolkit = AgenticToolkit(index)
    llm = LLMInterface(api_key=API_KEY, model=MODEL)

    # Получаем все чанки из источника
    all_chunks: Chunks = toolkit.retrieve_chunks(metadata={"metadata.source": SOURCE}, top_k=1000)
    print(f"Обнаружено чанков: {len(all_chunks)}")
    # Отфильтровываем только релевантные чанки (если нужно)
    marked_chunks_path = os.path.join(DATA_DIR, MARKED_CHUNKS_FILE)
    id_chunks = load_json(marked_chunks_path)
    all_chunks = filter_chunks_by_id(all_chunks, id_chunks["marked_chunks"]['relevant'])
    print(f"Обрабатывается чанков: {len(all_chunks)}...")

    agent = DiagnosisExtractorAgent(toolkit, llm)
    diagnoses_ = agent.run(all_chunks, source=SOURCE)

    pprint(diagnoses_, width=190)
    print("=" * 190)
    pprint(agent.reasoning_trace, width=190)

    diagnoses_path = os.path.join(DATA_DIR, DIAGNOSES_FILE)
    save_json(diagnoses_, diagnoses_path)
