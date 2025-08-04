import json
import requests
from typing import List, Dict, Any, Optional


class LLMInterface:
    """
    Обёртка для работы с OpenAI-совместимым API LM Studio (или любым другим сервером).
    """

    def __init__(
            self,
            api_key: str = "",
            model: str = "lmstudio-model",
            api_base: str = "http://localhost:1234/v1"
    ):
        """
        :param api_key: не нужен для LM Studio (оставьте пустым)
        :param model: имя модели (см. LM Studio)
        :param api_base: базовый URL LM Studio API
        """
        self.api_key = api_key
        self.model = model
        self.api_base = api_base.rstrip("/")

    def call(
            self,
            prompt: str = "",
            functions: Optional[List[Dict]] = None,
            function_call: Optional[str] = None,
            messages: Optional[List[Dict]] = None,
            **kwargs
    ) -> Dict[str, Any]:
        """
        Делает вызов к LM Studio API.
        :param prompt: Текст запроса (если messages не задан)
        :param functions: Описание функций для function calling (если поддерживается)
        :param function_call: "auto" | {"name": "имя_функции"} | None
        :param messages: Полный стек сообщений
        :param kwargs: temperature, max_tokens и др.
        :return: dict с content, function_call и др.
        """
        if messages is None:
            messages = [{"role": "user", "content": prompt}]
        payload = {
            "model": self.model,
            "messages": messages,
        }
        if functions is not None:
            payload["functions"] = functions
        if function_call is not None:
            payload["function_call"] = function_call
        # Добавляем прочие параметры (temperature, max_tokens...)
        payload.update(kwargs)
        headers = {"Content-Type": "application/json"}
        if self.api_key:  # вдруг LM Studio в будущем поддержит ключ
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self.api_base}/chat/completions"
        response = requests.post(url, headers=headers, data=json.dumps(payload), timeout=120)
        response.raise_for_status()
        result = response.json()
        choice = result["choices"][0]["message"]

        # Function calling (если поддерживается)
        if "function_call" in choice and choice["function_call"]:
            try:
                arguments = json.loads(choice["function_call"]["arguments"])
            except Exception:
                arguments = choice["function_call"]["arguments"]
            return {
                "function_name": choice["function_call"].get("name"),
                "arguments": arguments
            }
        return {"content": choice.get("content")}


# Пример использования:
if __name__ == "__main__":
    # LM Studio обычно не требует API-KEY
    llm = LLMInterface(model="Llama3-Med42-8B")  # Имя локальной модели из LM Studio
    prompt = "What are three symptoms of diabetes in children?"
    res = llm.call(prompt=prompt, temperature=0.1, max_tokens=500)
    print(res['content'])
