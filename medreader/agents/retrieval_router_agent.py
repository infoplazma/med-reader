"""
Модуль: retrieval_router_agent.py

Описание:
----------
RetrievalRouterAgent — агент-рутер, который с помощью LLM и кастомного промпта (Jinja2) выбирает наиболее релевантные
разделы/заголовки (headers) для поиска ответа на вопрос пользователя, опираясь на оглавления источников.
В reasoning trace сохраняется весь ход размышлений и решения.

Использование:
--------------
- Поддерживает объяснимость reasoning (tracing).
- Использует AgenticToolkit для доступа к источникам/headers.
- LLMInterface — для работы с OpenAI (или другим LLM).
- Промпты лежат в toolkit/prompt_templates (Jinja2).
"""

import json
from typing import List, Dict, Any, Optional, Tuple

from jinja2 import Environment, FileSystemLoader, Template
from medreader.toolkit.agentic_toolkit import AgenticToolkit
from medreader.utils.openai_utils import LLMInterface
from medreader.utils.json_response import clean_json_response
from medreader.agents.base_agent import BaseAgent


class RetrievalRouterAgent(BaseAgent):
    """
    Агент-рутер: выбирает релевантные разделы источников для поиска по вопросу.
    """

    def __init__(
            self,
            toolkit: AgenticToolkit,
            llm: LLMInterface,
            prompt_templates_dir: Optional[str] = "../toolkit/prompt_templates",
            template_file: Optional[str] = "retrieval_router_prompt.j2",
            name: Optional[str] = "RetrievalRouterAgent"
    ):
        """
        Инициализация RetrievalRouterAgent.

        :param toolkit: Инстанс AgenticToolkit для доступа к источникам и headers.
        :param llm: Обёртка для вызова LLM (например, OpenAI).
        :param prompt_templates_dir: Путь до папки с Jinja2-шаблонами для промптов (по умолчанию ../toolkit/prompt_templates).
        :param template_file: Имя файла-шаблона Jinja2 (по умолчанию retrieval_router_prompt.j2).
        :param name: Имя агента для reasoning trace (по умолчанию "RetrievalRouterAgent").
        """
        super().__init__(name)
        self.toolkit = toolkit
        self.llm = llm

        # Jinja2 env для шаблонов
        self.prompt_env = Environment(loader=FileSystemLoader(prompt_templates_dir))
        self.prompt_template: Template = self.prompt_env.get_template(template_file)

    def run(self, question: str, top_n: Optional[int] = 3) -> Dict[str, Any]:
        """
        Основная точка входа: ранжирует разделы источников по релевантности вопросу с помощью LLM.

        Args:
            question (str): Вопрос пользователя, по которому ищем релевантные разделы.
            top_n (int): Сколько релевантных разделов (headers) возвращать для каждого источника.

        Returns:
            Dict[str, Any]: Словарь с ключами:
                - "relevant_sources": Список релевантных разделов (headers) с reasoning по каждому.
                - "trace": reasoning trace (список шагов и решений).
                - "error_responses": ответы LLM, которые не удалось декодировать как JSON.
        """
        self.reset_trace()
        self.add_trace("start", f"Вопрос: {question}")

        # Получить список источников и их headers
        sources: List[str] = self.toolkit.get_source_list()
        self.add_trace("get_sources", f"Найдено источников: {sources}")

        headers_by_source: Dict[str, str] = self.toolkit.get_sources_with_headers_text()
        for source, headers in headers_by_source.items():
            self.add_trace("get_headers", f"The contents of '{source}' will be analyzed.")

        # Используем LLM для ранжирования заголовков по каждому источнику
        relevant, error_responses = llm_rank_headers(
            question=question,
            headers_by_source=headers_by_source,
            llm=self.llm,
            template=self.prompt_template,
            top_n=top_n
        )
        self.add_trace("llm_ranking", f"LLM выбрал релевантные headers: {relevant}")

        return {
            "relevant_sources": relevant,
            "trace": self.get_trace(),
            "error_responses": error_responses
        }


def llm_rank_headers(
        question: str,
        headers_by_source: Dict[str, str],
        llm: LLMInterface,
        template: Template,
        top_n: Optional[int] = 3
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Для каждого источника вызывает LLM для поиска релевантных headers (оглавлений).

    Args:
        question (str): Вопрос пользователя.
        headers_by_source (Dict[str, str]): Словарь: ключ — имя источника, значение — строка со всеми headers.
        llm (LLMInterface): Обёртка для вызова LLM (OpenAI, Groq и т.п.).
        template (Template): Jinja2-шаблон для промпта.
        top_n (int): Сколько максимум релевантных headers выбрать для каждого источника.

    Returns:
        Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
            - Первый элемент: список релевантных разделов вида [{'header': ..., 'reason': ..., 'source': ...}, ...]
            - Второй элемент: список "ошибок" или не-JSON ответов от LLM для аудита.
    """
    relevant: List[Dict[str, Any]] = []
    error_responses: List[Dict[str, Any]] = []

    for source, headers in headers_by_source.items():
        prompt = template.render(
            question=question,
            source=source,
            headers=headers,
            top_n=top_n
        )

        # Вызов LLM, без function calling (LLM должен вернуть JSON-ответ)
        raw_response = llm.call(prompt=prompt, temperature=0)
        response = clean_json_response(raw_response["content"])

        # Пробуем разобрать JSON — если LLM выполнил инструкцию
        try:
            ranked = json.loads(response)
            if isinstance(ranked, list):
                for item in ranked:
                    # Добавим info об источнике, если нужно
                    item["source"] = source
                    relevant.append(item)
            else:
                error_responses.append({"source": source, "raw_ranked": ranked})
        except Exception:
            # Если LLM ответил невалидным json, просто сохраняем для аудита
            error_responses.append({
                "source": source,
                "raw_response": raw_response
            })

    return relevant, error_responses


if __name__ == "__main__":
    """
    Тестирование RetrievalHeadersAgent:
    - Инициализирует базу знаний, инструменты и LLM.
    - Запускает агента-рутер с вопросом пользователя.
    - Показывает reasoning trace и релевантные headers для поиска.
    """
    import os
    from dotenv import load_dotenv
    from medreader.models.vector_chunk_index import VectorChunkIndex
    from medreader.toolkit.agentic_toolkit import AgenticToolkit
    from medreader.utils.openai_utils import LLMInterface

    # 1. Загрузить переменные окружения
    load_dotenv()
    API_KEY = os.getenv("API_KEY_OPENAI")
    if not API_KEY:
        print("API_KEY_OPENAI не найден, тест остановлен.")
        exit(0)

    # 2. Пути к данным и индексам
    DATA_DIR = "../data"
    PROMPT_TEMPLATES_DIR = "../toolkit/prompt_templates"
    TEMPLATE_FILE = "retrieval_router_prompt.j2"
    MONGO_URL = "mongodb://localhost:27017"
    DB_NAME = "mydatabase"
    COLLECTION_NAME = "chunks"
    FAISS_PATH = "chunks.index"

    TOP_N = 30
    MODEL = "gpt-3.5-turbo"  # "gpt-4o", "gpt-4o-mini"
    # MODEL = "gpt-4o-mini"

    # 3. Инициализация компонентов
    faiss_path = os.path.join(DATA_DIR, FAISS_PATH)
    index = VectorChunkIndex(MONGO_URL, DB_NAME, COLLECTION_NAME, faiss_path)
    toolkit = AgenticToolkit(index)
    llm = LLMInterface(api_key=API_KEY, model=MODEL)

    # 4. Создать агента-рутер
    router_agent = RetrievalRouterAgent(
        toolkit=toolkit,
        llm=llm,
        prompt_templates_dir=PROMPT_TEMPLATES_DIR,  # путь к Jinja2-промптам
        template_file=TEMPLATE_FILE
    )

    # 5. Запрос пользователя
    question = "Основные причины и симптомы сахарного диабета у детей"
    question = "Main Causes and Symptoms of Hepatitis in Children"
    question = "Main Causes and Symptoms of Diabetes in Children"
    question = "Which headers relate to the description of diseases?" #  diabetes

    # 6. Запустить агента
    result = router_agent.run(question, top_n=TOP_N)

    # 7. Вывести trace reasoning и релевантные оглавления
    print("=== Reasoning Trace ===")
    for step in result["trace"]:
        print(f"{step['step']}: {step['info']}")

    print("\n=== LLM-выбор релевантных оглавлений (headers) ===")
    for i, header in enumerate(result["relevant_sources"], 1):
        print(f"{i}. '{header.get('source', 'Not found source')}': {header.get('header', '')}\n   Reason: {header.get('reason', '')}\n")

    # 8. (опционально) ошибки парсинга
    if result.get("error_responses"):
        print("\n=== Не удалось распарсить ответ LLM для некоторых источников ===")
        for err in result["error_responses"]:
            print(err)
