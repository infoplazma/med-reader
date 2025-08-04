"""
Модуль: symptoms_agent.py

Описание:
----------
SymptomsAgent — агент для автоматического извлечения перечня и описаний симптомов (с порядком значимости и кратким объяснением)
по конкретному диагнозу из медицинских источников на основе чанков (Chunks).
Использует AgenticToolkit для доступа к данным и LLMInterface для генерации структурированного результата.
Результат полностью совместим с полем "accompanying_symptoms" в структуре diagnoses_data.json.

Аргументы конструктора:
-----------------------
- toolkit: AgenticToolkit — инструменты поиска и фильтрации чанков.
- llm: LLMInterface — обёртка для общения с языковой моделью (например, OpenAI).
- prompt_templates_dir: str — путь к директории с Jinja2-промптами (по умолчанию '../toolkit/prompt_templates').
- template_file: str — имя Jinja2-шаблона для extraction (по умолчанию 'extraction_symptoms.j2').
- name: str — имя агента (по умолчанию "SymptomsAgent").

Использование:
--------------
agent = SymptomsAgent(toolkit, llm)
symptoms = agent.run(diagnosis_section_chunks, diagnosis_name="Adenovirus infection", top_n=15)
"""

from typing import List, Dict, Any
from medreader.toolkit.agentic_toolkit import AgenticToolkit, Chunks
from medreader.utils.openai_utils import LLMInterface
from medreader.agents.base_agent import BaseAgent


class SymptomsAgent(BaseAgent):
    """
    Агент для извлечения симптомов, их порядка значимости и объяснения на основе чанков источника.
    """

    def __init__(
            self,
            toolkit: AgenticToolkit,
            llm: LLMInterface,
            prompt_templates_dir: str = "../toolkit/prompt_templates",
            template_file: str = "extraction_symptoms.j2",
            name: str = "SymptomsAgent"
    ):
        """
        :param toolkit: AgenticToolkit для поиска по базе.
        :param llm: LLMInterface для общения с языковой моделью.
        :param prompt_templates_dir: Путь к папке с j2-промптами.
        :param template_file: Имя файла-шаблона j2-промпта.
        :param name: Имя агента.
        """
        super().__init__(name)
        self.toolkit = toolkit
        self.llm = llm

        from jinja2 import Environment, FileSystemLoader
        self.prompt_env = Environment(loader=FileSystemLoader(prompt_templates_dir))
        self.prompt_template = self.prompt_env.get_template(template_file)

    def run(self, diagnosis_section_chunks: Chunks, diagnosis_name: str, top_n: int = 15) -> List[Dict[str, Any]]:
        """
        Извлекает список симптомов, их порядок и объяснения на английском языке.

        :param diagnosis_section_chunks: Чанки, относящиеся к диагнозу.
        :param diagnosis_name: Название диагноза (на английском).
        :param top_n: Максимальное число возвращаемых симптомов.
        :return: Список словарей с симптомами (для diagnoses_data.json).
        """
        # Формируем текстовый контекст из чанков
        context = "\n\n".join(chunk["text"] for chunk in diagnosis_section_chunks)

        # Генерируем промпт по шаблону Jinja2
        prompt = self.prompt_template.render(
            diagnosis=diagnosis_name,
            context=context,
            top_n=top_n
        )

        # Вызываем LLM
        response = self.llm.call(prompt=prompt, temperature=0.1, max_tokens=900)
        try:
            result = response["content"]
            import json
            symptoms = json.loads(result)
        except Exception:
            symptoms = []
        return symptoms
