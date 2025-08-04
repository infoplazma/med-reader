"""
Agent: ChunkRelevanceAgent

Назначение:
- Классифицирует каждый чанк источника как 'relevant' (может содержать описание диагноза) или 'irrelevant' (структурный, служебный, справочный).
- Использует LLM с jinja2-промптом.
- Возвращает: {'relevant': [...], 'irrelevant': [...]}
"""

import json
from typing import List, Dict, Any, Optional

from jinja2 import Environment, FileSystemLoader, Template
from tqdm import tqdm

from medreader.toolkit.agentic_toolkit import AgenticToolkit, Chunks
from medreader.utils.openai_utils import LLMInterface
from medreader.agents.base_agent import BaseAgent
from medreader.utils.json_response import clean_json_response


class ChunkRelevanceAgent(BaseAgent):
    def __init__(
            self,
            toolkit: AgenticToolkit,
            llm: LLMInterface,
            prompt_templates_dir: str = "../toolkit/prompt_templates",
            template_file: str = "chunk_relevance.j2",
            name: str = "ChunkRelevanceAgent"
    ):
        super().__init__(name)
        self.toolkit = toolkit
        self.llm = llm
        self.prompt_env = Environment(loader=FileSystemLoader(prompt_templates_dir))
        self.prompt_template: Template = self.prompt_env.get_template(template_file)

    def run(
            self,
            all_chunks: Chunks,
            source: Optional[str] = None
    ) -> Dict[str, List[str]]:
        """
        Классифицирует чанки на релевантные и мусорные.
        :return: {"relevant": [<id>, ...], "irrelevant": [<id>, ...]}
        """
        self.reset_trace()
        self.add_trace("start", f"Source: {source}, Chunks: {len(all_chunks)}")
        relevant: List[str] = []
        irrelevant: List[str] = []

        with tqdm(all_chunks, desc="Classifying chunks") as pbar:
            for idx, chunk in enumerate(pbar, 1):
                header = chunk.get("header", "")
                text = chunk.get("text", "")
                _id = chunk.get("_id") or chunk.get("id")
                if not _id:
                    self.add_trace("error", {"idx": idx, "msg": "No _id in chunk", "header": header})
                    continue

                prompt = self.prompt_template.render(header=header, text=text)
                raw_response = self.llm.call(prompt=prompt, temperature=0.0, max_tokens=256)
                response = clean_json_response(raw_response["content"])
                try:
                    label = json.loads(response).get("label", "irrelevant")
                    if label == "relevant":
                        relevant.append(str(_id))
                    else:
                        irrelevant.append(str(_id))
                except Exception as e:
                    self.add_trace("error", {
                        "chunk_idx": idx,
                        "header": header,
                        "exception": str(e),
                        "response": response
                    })

        self.add_trace("finish", f"Relevant: {len(relevant)}, Irrelevant: {len(irrelevant)}")
        return {"relevant": relevant, "irrelevant": irrelevant}


# ==== Пример использования ====
if __name__ == "__main__":
    import os
    from pprint import pprint

    from dotenv import load_dotenv
    from core.utils import save_json
    from medreader.models.vector_chunk_index import VectorChunkIndex

    load_dotenv()
    API_KEY = os.getenv("API_KEY_OPENAI")
    MODEL = "gpt-4o"  # "gpt-4o" или "gpt-3.5-turbo"
    SOURCE = "Easy Paediatrics.pdf"

    DATA_DIR = "../data"
    MONGO_URL = "mongodb://localhost:27017"
    DB_NAME = "mydatabase"
    COLLECTION_NAME = "chunks"
    FAISS_PATH = "chunks.index"
    MARKED_CHUNKS_FILE = "marked_chunks.json"

    faiss_path = os.path.join(DATA_DIR, FAISS_PATH)
    index = VectorChunkIndex(MONGO_URL, DB_NAME, COLLECTION_NAME, faiss_path)
    toolkit = AgenticToolkit(index)
    llm = LLMInterface(api_key=API_KEY, model=MODEL)

    # Получаем все чанки из источника
    all_chunks: Chunks = toolkit.retrieve_chunks(metadata={"metadata.source": SOURCE}, top_k=1000)
    print(f"Обрабатывается чанков: {len(all_chunks)}...")

    agent = ChunkRelevanceAgent(toolkit, llm)
    marked_chunks = agent.run(all_chunks, source=SOURCE)

    pprint(marked_chunks, width=190)
    print(f"\n relevant:{len(marked_chunks['relevant'])}  irrelevant:{len(marked_chunks['irrelevant'])}")
    print("=" * 190)
    pprint(agent.reasoning_trace, width=190)

    marked_chunks_path = os.path.join(DATA_DIR, MARKED_CHUNKS_FILE)
    save_json({"source": SOURCE, "marked_chunks": marked_chunks}, marked_chunks_path)
