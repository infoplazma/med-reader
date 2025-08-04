# agents/context_collector_agent.py

from typing import List, Dict, Any, Optional, Set, Tuple
from medreader.toolkit.agentic_toolkit import AgenticToolkit
from medreader.agents.base_agent import BaseAgent


class ContextCollectorAgent(BaseAgent):
    """
    Агент, собирающий полный контекст: по headers, их родителям и дочерним разделам,
    плюс семантический поиск через FAISS.
    """

    def __init__(self, toolkit: AgenticToolkit, name: str = "ContextCollectorAgent"):
        super().__init__(name)
        self.toolkit = toolkit

    def run(
            self,
            relevant_headers: List[Dict[str, Any]],
            user_query: str,
            top_k_semantic: int = 3,
            expand_parent: bool = True,
            expand_children: bool = True
    ) -> Dict[str, Any]:
        """
        :param relevant_headers: [{header, source}] - что нашёл RetrievalRouterAgent
        :param user_query: исходный вопрос пользователя
        :param top_k_semantic: сколько чанков добавить по смыслу
        :param expand_parent: добавлять родительские разделы
        :param expand_children: добавлять подзаголовки (если есть)
        :return: dict с 'context_chunks', 'trace'
        """
        self.reset_trace()
        collected_chunks: List[Dict[str, Any]] = []
        seen_keys: Set[Tuple[str, str]] = set()  # (header, source)

        # 1. Поиск чанков по headers/source и расширение контекста
        for h in relevant_headers:
            header = h.get("header")
            source = h.get("source")
            if not (header and source):
                continue
            # Основной чанк
            chunks = self.toolkit.index.find_by_metadata({
                "header": header,
                "metadata.source": source
            })
            for ch in chunks:
                key = (ch.get("header"), ch.get("metadata", {}).get("source"))
                if key not in seen_keys:
                    collected_chunks.append(ch)
                    seen_keys.add(key)

                # Parent (родительский раздел)
                if expand_parent:
                    path = ch.get("path", [])
                    if len(path) > 1:
                        parent_header = path[-2]  # предпоследний элемент
                        parent_chunks = self.toolkit.index.find_by_metadata({
                            "header": parent_header,
                            "metadata.source": source
                        })
                        for pch in parent_chunks:
                            pkey = (pch.get("header"), pch.get("metadata", {}).get("source"))
                            if pkey not in seen_keys:
                                collected_chunks.append(pch)
                                seen_keys.add(pkey)
                                self.add_trace("add_parent", f"Добавлен parent: {parent_header} из {source}")

                # Children (подразделы)
                if expand_children:
                    # Найти чанки, у которых path начинается как path текущего + еще 1 уровень
                    child_path = ch.get("path", [])
                    if child_path:
                        child_level = len(child_path) + 1
                        child_chunks = self.toolkit.index.collection.find({
                            "metadata.source": source,
                            "path.0": {"$exists": True},
                            "header": {"$ne": header}
                        })
                        for cch in child_chunks:
                            cpath = cch.get("path", [])
                            if cpath[:len(child_path)] == child_path and len(cpath) == child_level:
                                ckey = (cch.get("header"), cch.get("metadata", {}).get("source"))
                                if ckey not in seen_keys:
                                    collected_chunks.append(cch)
                                    seen_keys.add(ckey)
                                    self.add_trace("add_child", f"Добавлен child: {cch.get('header')} из {source}")

            self.add_trace("structural_lookup", f"Обработан header='{header}', source='{source}'")

        # 2. Семантический поиск (FAISS)
        sem_chunks = self.toolkit.retrieve_chunks(query=user_query, top_k=top_k_semantic)
        unique_sem_chunks = [
            ch for ch in sem_chunks if (ch.get("header"), ch.get("metadata", {}).get("source")) not in seen_keys
        ]
        collected_chunks.extend(unique_sem_chunks)
        for ch in unique_sem_chunks:
            self.add_trace("semantic_lookup", f"Добавлен семантический чанк: {ch.get('header')}")

        self.add_trace("finish", f"Всего собрано чанков (dedup): {len(collected_chunks)}")
        return {
            "context_chunks": collected_chunks,
            "trace": self.get_trace()
        }


# Тестирование — как и раньше
if __name__ == "__main__":
    import os
    from pprint import pprint
    from dotenv import load_dotenv
    from medreader.models.vector_chunk_index import VectorChunkIndex
    from medreader.toolkit.agentic_toolkit import AgenticToolkit

    load_dotenv()
    DATA_DIR = "../data"
    MONGO_URL = "mongodb://localhost:27017"
    DB_NAME = "mydatabase"
    COLLECTION_NAME = "chunks"
    FAISS_PATH = "chunks.index"
    faiss_path = os.path.join(DATA_DIR, FAISS_PATH)
    index = VectorChunkIndex(MONGO_URL, DB_NAME, COLLECTION_NAME, faiss_path)
    toolkit = AgenticToolkit(index)

    relevant_headers = [
        {"header": "hepatitis a*", "source": "Guide-to-Common-Childhood-Infections-2023_Final-Approved.pdf"},
        {"header": "hepatitis b*", "source": "Guide-to-Common-Childhood-Infections-2023_Final-Approved.pdf"},
        {"header": "5 infectious diseases", "source": "Easy Paediatrics.pdf"},
        {"header": "12 liver", "source": "Easy Paediatrics.pdf"},
        {"header": "13 renal medicine", "source": "Easy Paediatrics.pdf"},
    ]
    user_query = "Main Causes and Symptoms of Hepatitis in Children"

    agent = ContextCollectorAgent(toolkit)
    result = agent.run(relevant_headers, user_query, top_k_semantic=6)

    print("=== Trace ===")
    for step in result["trace"]:
        print(f"{step['step']}: {step['info']}")
    print("\n=== Собранные чанки ===")
    for i, ch in enumerate(result["context_chunks"], 1):
        print(f"\n[{i}] {ch.get('header')} — {ch.get('metadata', {}).get('source')}\n{ch.get('text', '')[:300]} ...")

    print("="*170)
    result = toolkit.retrieve_chunks(metadata={"header": "infectious disease basics"})
    pprint(result, width=180)
