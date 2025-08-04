# orchestration/agentic_workflow.py
from typing import Any

from medreader.toolkit.agentic_toolkit import AgenticToolkit
from medreader.orchestration.reasoning_trace import ReasoningTrace
from medreader.utils.openai_utils import LLMInterface


class OrchestratorAgent:
    """
    Управляет reasoning workflow, вызывает LLM и инструменты toolkit.
    """

    def __init__(self, toolkit: AgenticToolkit, llm: LLMInterface):
        self.toolkit = toolkit
        self.llm = llm

    def run(self, question: str, trace: ReasoningTrace) -> Any:
        """
        Основной цикл reasoning: вызывает поиск, вызывает LLM, логирует шаги.
        """
        # 1. Retrieve chunks
        chunks = self.toolkit.retrieve_chunks(query=question, top_k=5)
        trace.log("retrieve_chunks", question, [ch["header"] for ch in chunks])

        # 2. Build LLM prompt
        prompt = self.toolkit.build_llm_prompt(chunks, max_tokens=3000)
        trace.log("build_llm_prompt", chunks, prompt)

        # 3. Сформулировать функцию, которую LLM должен вызвать (пример)
        functions = [
            {
                "name": "answer_question",
                "description": "Дать точный, структурированный ответ на вопрос по предоставленному контексту.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "answer": {"type": "string"},
                        "sources": {"type": "array", "items": {"type": "string"}}
                    },
                    "required": ["answer"]
                }
            }
        ]
        # 4. Вызов LLM через function calling
        result = self.llm.call(
            prompt=f"Ответь на вопрос используя только предоставленный контекст:\nВопрос: {question}\nКонтекст:\n{prompt}",
            functions=functions,
            function_call={"name": "answer_question"},
        )
        trace.log("llm_call", {"prompt": prompt, "functions": functions}, result)
        return result


# --- Пример запуска ---

if __name__ == "__main__":
    import os
    from dotenv import load_dotenv
    # Подготовить toolkit и LLM
    from medreader.models.vector_chunk_index import VectorChunkIndex

    load_dotenv()
    # api openai key
    API_KEY = os.getenv("API_KEY_OPENAI")
    # === ПУТИ К ФАЙЛАМ ===
    DATA_DIR = "../data"
    # === БАЗЫ ДАННЫХ ===
    MONGO_URL = "mongodb://localhost:27017"
    DB_NAME = "mydatabase"
    COLLECTION_NAME = "chunks"
    FAISS_PATH = "chunks.index"

    # Инициализация index и toolkit
    faiss_path = os.path.join(DATA_DIR, FAISS_PATH)
    index = VectorChunkIndex(MONGO_URL, DB_NAME, COLLECTION_NAME, faiss_path)

    toolkit = AgenticToolkit(index)
    llm = LLMInterface(api_key=API_KEY, model="gpt-4o")
    trace = ReasoningTrace()
    orchestrator = OrchestratorAgent(toolkit, llm)
    result = orchestrator.run("What is metabolism?", trace)
    print("RESULT:", result)
    print("\n--- REASONING TRACE ---")
    print(trace)
