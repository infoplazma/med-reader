# agents/diagnosis_filter_agent.py

"""
Agent: DiagnosisFilterAgent

Назначение:
- Фильтрует список диагнозов (List[Dict[str, Any]]) по заданным полям на пустые или None-значения.
- Можно обрезать результат до длины n_len (по умолчанию возвращает все).

Пример использования:
    agent = DiagnosisFilterAgent()
    filtered = agent.run(diagnoses, fields=["diagnosis_code", "accompanying_symptoms"], n_len=50)
"""

from typing import List, Dict, Any, Optional

from medreader.agents.base_agent import BaseAgent


class DiagnosisFilterAgent(BaseAgent):
    """
    Фильтрует diagnoses по пустым или None-полям.
    """

    def __init__(self, name: str = "DiagnosisFilterAgent"):
        self.name = name

    def run(
            self,
            diagnoses: List[Dict[str, Any]],
            fields: List[str],
            n_len: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Возвращает только те элементы, где ВСЕ указанные поля НЕ пустые и НЕ None.

        :param diagnoses: Список диагнозов (List[Dict[str, Any]])
        :param fields: Список полей, по которым фильтровать
        :param n_len: Обрезать по длине (по умолчанию не обрезает)
        :return: Отфильтрованный (и, возможно, обрезанный) список диагнозов
        """

        def is_valid(entry: Dict[str, Any]) -> bool:
            for field in fields:
                value = entry.get(field, None)
                # None, пустой список, пустая строка — считаем пустым
                if value is None or value == "" or (isinstance(value, list) and len(value) == 0):
                    return False
            return True

        filtered = [entry for entry in diagnoses if is_valid(entry)]

        if n_len is not None:
            return filtered[:n_len]
        return filtered


# ==== Пример использования ====
if __name__ == "__main__":
    # Пример данных
    diagnoses = [
        {"diagnosis_code": "A01", "accompanying_symptoms": [1, 2], "diagnosis_description": "Test1"},
        {"diagnosis_code": None, "accompanying_symptoms": [], "diagnosis_description": "Test2"},
        {"diagnosis_code": "B05", "accompanying_symptoms": [], "diagnosis_description": "Test3"},
        {"diagnosis_code": "C10", "accompanying_symptoms": [5], "diagnosis_description": ""},
    ]
    agent = DiagnosisFilterAgent()
    # Оставить только те, у кого diagnosis_code и accompanying_symptoms непустые
    filtered = agent.run(diagnoses, fields=["diagnosis_code", "accompanying_symptoms"])
    print("Filtered:\n", filtered)
    # Обрезать до первых 1 результата
    filtered_short = agent.run(diagnoses, fields=["diagnosis_code", "accompanying_symptoms"], n_len=1)
    print("Filtered limited:\n", filtered_short)
