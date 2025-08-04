import requests
from typing import Optional, List, Dict, Union, Literal
import logging


class LlmClient:
    """
    Клиент для взаимодействия с API языковых моделей.
    Поддерживает работу с OpenAI-подобными API и LM Studio через единый интерфейс.
    """

    def __init__(self, model: str, url: str, api_key: Optional[str] = None):
        """
        Инициализация клиента LLM.

        Args:
            model (str): Название используемой модели
            url (str): URL API конечной точки
            api_key (Optional[str]): API ключ для аутентификации (если требуется)
        """
        self.model: str = model
        self.url: str = url
        self.api_key: Optional[str] = api_key
        self.logger = logging.getLogger(__name__)

    def open_ai(self,
                user: str,
                system: Optional[str] = None,
                assistant: Optional[str] = None,
                temperature: float = 0.0,
                stream: bool = False) -> str:
        """
        Отправляет запрос к OpenAI-подобному API.

        Args:
            user (str): Сообщение пользователя
            system (Optional[str]): Системное сообщение
            assistant (Optional[str]): Сообщение ассистента
            temperature (float): Температура генерации (0.0 - 2.0)
            stream (bool): Флаг потоковой передачи ответа

        Returns:
            str: Сгенерированный текст ответа

        Raises:
            RuntimeError: При ошибке запроса к API
        """
        messages: List[Dict[str, str]] = [{"role": "user", "content": user}]
        if system:
            messages.append({"role": "system", "content": system})
        if assistant:  # Изменено с elif на if, чтобы оба условия могли сработать
            messages.append({"role": "assistant", "content": assistant})

        data: Dict[str, Union[str, List, float, bool]] = {
            "messages": messages,
            "model": self.model,
            "stream": stream,
            "temperature": temperature
        }

        try:
            headers: Dict[str, str] = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}" if self.api_key else ""
            }
            response = requests.post(self.url, headers=headers, json=data)
            response.raise_for_status()
            result: Dict = response.json()
            raw_content: str = result["choices"][0]["message"]["content"]
            return raw_content.strip()
        except requests.RequestException as e:
            self.logger.error(f"Ошибка API: {getattr(e.response, 'status_code', 'Unknown')} - {str(e)}")
            raise RuntimeError(f"Ошибка при запросе к API '{self.model}': {str(e)}") from e

    def lm_studio(self,
                  prompt: str,
                  max_tokens: Optional[int] = None,
                  temperature: float = 0.1,
                  top_p: Optional[float] = None,
                  stop: Optional[List[str]] = None,
                  stream: bool = False) -> str:
        """
        Отправляет запрос к LM Studio и получает ответ от модели.

        Args:
            prompt (str): Входной запрос/промпт
            max_tokens (Optional[int]): Максимальное количество токенов в ответе
            temperature (float): Температура генерации (0.0 - 1.0)
            top_p (Optional[float]): Параметр top-p сэмплирования
            stop (Optional[List[str]]): Список стоп-слов/фраз
            stream (bool): Флаг потоковой передачи ответа

        Returns:
            str: Сгенерированный текст ответа

        Raises:
            RuntimeError: При ошибке запроса к API
        """
        headers: Dict[str, str] = {"Content-Type": "application/json"}

        payload: Dict[str, Union[str, int, float, bool, List[str]]] = {
            "model": self.model,
            "prompt": prompt,
            "temperature": temperature
        }

        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if top_p is not None:
            payload["top_p"] = top_p
        if stop is not None:
            payload["stop"] = stop
        if stream:
            payload["stream"] = stream

        try:
            response = requests.post(self.url, json=payload, headers=headers)
            response.raise_for_status()
            data: Dict = response.json()
            generated_text: str = data.get("choices", [{}])[0].get("text", "").strip()
            return generated_text
        except requests.RequestException as e:
            self.logger.error(f"Ошибка LM Studio API: {getattr(e.response, 'status_code', 'Unknown')} - {str(e)}")
            raise RuntimeError(f"Ошибка при обращении к API LM Studio '{self.model}': {str(e)}") from e

    def __call__(self,
                 user: str,
                 system: Optional[str] = None,
                 assistant: Optional[str] = None,
                 temperature: float = 0.0,
                 max_tokens: Optional[int] = None,
                 top_p: Optional[float] = None,
                 stop: Optional[List[str]] = None,
                 stream: bool = False,
                 client: Literal["openai", "lmstudio"] = "openai") -> str:
        """
        Универсальный метод для вызова клиента с выбором типа API.

        Args:
            user (str): Сообщение пользователя
            system (Optional[str]): Системное сообщение
            assistant (Optional[str]): Сообщение ассистента
            temperature (float): Температура генерации
            max_tokens (Optional[int]): Максимальное количество токенов (для LM Studio)
            top_p (Optional[float]): Параметр top-p (для LM Studio)
            stop (Optional[List[str]]): Список стоп-слов (для LM Studio)
            stream (bool): Флаг потоковой передачи ответа
            client (Literal["openai", "lmstudio"]): Тип API клиента

        Returns:
            str: Сгенерированный текст ответа

        Raises:
            ValueError: При неверном значении client
        """
        client = client.lower()
        if client == "openai":
            return self.open_ai(user, system, assistant, temperature, stream)
        elif client == "lmstudio":
            messages: List[Dict[str, str]] = [{"role": "user", "content": user}]
            if system:
                messages.append({"role": "system", "content": system})
            if assistant:  # Изменено с elif на if
                messages.append({"role": "assistant", "content": assistant})
            prompt = self._convert_messages_to_prompt(messages)
            print(f"{prompt=}")
            return self.lm_studio(prompt, max_tokens, temperature, top_p, stop, stream)
        else:
            raise ValueError(f"Неизвестный тип клиента: {client}. Ожидается 'openai' или 'lmstudio'")

    @staticmethod
    def _convert_messages_to_prompt(messages: List[Dict[str, str]]) -> str:
        """
        Конвертирует сообщения в формате OpenAI в текстовый промпт.

        Args:
            messages (List[Dict[str, str]]): Список сообщений с ролями и содержимым

        Returns:
            str: Отформатированный текстовый промпт
        """
        prompt: str = ""
        for msg in messages:
            role: str = msg["role"]
            content: str = msg["content"]
            if role == "system":
                prompt += f"[system role]: {content}\n\n"
            elif role == "user":
                prompt += f"{content}\n"
            elif role == "assistant":
                prompt += f"assistant: {content}\n"
        return prompt.strip()  # Удаляем лишние пробелы в конце


if __name__ == "__main__":
    import os
    from dotenv import load_dotenv

    CONTENT = "Describe briefly the ICD-10 disease system"

    load_dotenv()
    # MODEL = "grok-2"
    # URL = "https://api.x.ai/v1/chat/completions"
    # API_KEY = os.getenv("API_KEY_GROK")
    #
    # URL = "https://api.openai.com/v1/chat/completions"
    # API_KEY = os.getenv("API_KEY_OPENAI")
    # MODEL = "gpt-4o"
    # CLIENT = "openai"
    # # Создание экземпляра класса и запуск обработки
    # client = LlmClient(model=MODEL, url=URL, api_key=API_KEY)
    # response = client("Привет!", system="Ты дружелюбный помощник", client=CLIENT)
    # print(f"{CLIENT}: {response}")

    URL = "http://localhost:1234/v1/completions"
    MODEL = "deepseek-r1-distill-qwen-7b"
    CLIENT = "lmstudio"
    # Создание экземпляра класса и запуск обработки
    client = LlmClient(model=MODEL, url=URL)
    response = client(CONTENT, max_tokens=1000, client=CLIENT)
    print(f"{CLIENT}: {response}")
