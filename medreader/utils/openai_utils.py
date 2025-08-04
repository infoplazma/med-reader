"""
Модуль: llm_interface.py

Описание:
----------
Этот модуль предоставляет обёртку `LLMInterface` для работы с OpenAI Chat API, включая поддержку function calling.
Позволяет легко интегрировать вызовы LLM с различными функциями, получать структурированные ответы (JSON), а также
быстро тестировать разные сценарии (search, summary, routing и др.).

Рекомендуется использовать в связке с AgenticToolkit и оркестраторами для построения reasoning pipeline.

Требования:
-----------
- openai>=1.0
- python-dotenv (если хотите хранить ключ в .env)

Использование:
--------------
from llm_interface import LLMInterface

llm = LLMInterface(api_key="sk-...", model="gpt-4o")
response = llm.call(prompt="What is the capital of France?")

С function calling:
response = llm.call(
    prompt="Найди сведения о диабете",
    functions=[...описание функции...],
    function_call="auto"
)
"""

import json
from typing import List, Dict, Any, Optional
import openai


class LLMInterface:
    """
    Обёртка над OpenAI function calling API.
    """

    def __init__(self, api_key: str, model: str = "gpt-4o"):
        openai.api_key = api_key
        self.model = model

    def call(
            self,
            prompt: str,
            functions: Optional[List[Dict]] = None,
            function_call: Optional[str] = None,
            messages: Optional[List[Dict]] = None,
            **kwargs
    ) -> Dict[str, Any]:
        """
        Делает вызов к OpenAI с поддержкой function calling.
        Возвращает structured output.

        :param prompt: User prompt (ignored if messages задан явно)
        :param functions: Список function specs для function calling
        :param function_call: "auto" | {"name": "имя_функции"} | None
        :param messages: Персональный стек сообщений (опционально)
        :param kwargs: Прочие параметры OpenAI
        :return: dict с content или function_call результатом
        """
        if messages is None:
            messages = [{"role": "user", "content": prompt}]
        response = openai.chat.completions.create(
            model=self.model,
            messages=messages,
            functions=functions,
            function_call=function_call,
            **kwargs
        )
        result = response.choices[0].message
        # Если это function call — вернуть parsed arguments
        if hasattr(result, "function_call") and result.function_call:
            try:
                arguments = json.loads(result.function_call.arguments)
                return {"function_name": result.function_call.name, "arguments": arguments}
            except Exception as e:
                return {"function_name": result.function_call.name, "arguments": result.function_call.arguments,
                        "error": str(e)}
        return {"content": result.content}


if __name__ == "__main__":
    """
    Мини-тест работы модуля: вызывает простую функцию поиска через function calling.
    Требует наличия переменной окружения API_KEY_OPENAI или openai_ключа.
    """
    import os
    from dotenv import load_dotenv

    from core.utils import pretty_print_json

    load_dotenv()
    API_KEY = os.getenv("API_KEY_OPENAI")
    if not API_KEY:
        print("Не найден API_KEY_OPENAI в .env или окружении. Пропускаем тест.")
        exit(0)

    # Пример описания функции (OpenAI формат function calling)
    search_function = [{
        "name": "search_chunks",
        "description": "Semantic search в базе знаний по вопросу пользователя",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Запрос пользователя для поиска"},
                "top_k": {"type": "integer", "default": 3, "description": "Сколько результатов вернуть"},
            },
            "required": ["query"]
        }
    }]

    # Пример запроса
    prompt = "Найди сведения о симптомах сахарного диабета у детей"

    llm = LLMInterface(api_key=API_KEY, model="gpt-4o")
    result = llm.call(
        prompt=prompt,
        functions=search_function,
        function_call="auto",
        temperature=0.1,
        max_tokens=512
    )

    print("\n=== Function calling ответ ===")
    pretty_print_json(result)
