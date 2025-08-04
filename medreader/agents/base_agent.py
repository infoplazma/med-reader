# agents/base_agent.py

from typing import Dict, Any, List, Optional


class BaseAgent:
    """
    Базовый класс для всех агентов в системе.
    Сохраняет trace reasoning и стандартный интерфейс.
    """

    def __init__(self, name: str = "BaseAgent", input_max_tokens: int = 13000, output_max_tokens: int = 900):
        self.name = name
        self.reasoning_trace: List[Dict[str, Any]] = []
        self.input_max_tokens = input_max_tokens
        self.output_max_tokens = output_max_tokens

    def add_trace(self, step: str, info: Any):
        """
        Добавляет шаг reasoning в trace.
        """
        self.reasoning_trace.append({"step": step, "info": info})

    def get_trace(self) -> List[Dict[str, Any]]:
        return self.reasoning_trace

    def reset_trace(self):
        self.reasoning_trace = []

    def run(self, *args, **kwargs) -> Any:
        """
        Основной метод для переопределения потомками.
        """
        raise NotImplementedError("Реализуйте в наследнике!")
