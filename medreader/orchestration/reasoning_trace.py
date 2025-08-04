# orchestration/reasoning_trace.py
import json
from typing import List, Dict, Any


class ReasoningTrace:
    """
    Логирует шаги reasoning для каждой итерации/шага агента.
    """

    def __init__(self):
        self.steps: List[Dict[str, Any]] = []

    def log(self, action: str, input_: Any, output: Any, notes: str = "") -> None:
        self.steps.append({
            "action": action,
            "input": input_,
            "output": output,
            "notes": notes
        })

    def __repr__(self):
        return json.dumps(self.steps, indent=2, ensure_ascii=False)
