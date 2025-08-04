# agents/diagnosis_code_agent.py

"""
Agent: DiagnosisCodeAgent

Назначение:
- Проходит по каждому элементу enriched-diagnoses-structure (List[Dict[str, Any]]).
- Добавляет ключ 'diagnosis_code' (ICD-10 код, либо None если не найден) для каждого диагноза.
- Расширяет данные для дальнейших агентов (symptoms, recommendations и пр.), не нарушая формат пайплайна.
"""

import json
import difflib
from typing import List, Dict, Any, Optional, Tuple

from jinja2 import Environment, FileSystemLoader, Template
from tqdm import tqdm

from medreader.agents.base_agent import BaseAgent
from medreader.utils.json_response import clean_json_response
from medreader.utils.openai_utils import LLMInterface


class DiagnosisCodeAgent(BaseAgent):
    """
    Agent for mapping each diagnosis in a medical knowledge pipeline
    to its ICD-10 code. Works as part of the diagnosis data enrichment process.
    """

    def __init__(
            self,
            icd_dict: Dict[str, str],
            llm: LLMInterface,
            prompt_templates_dir: str = "../toolkit/prompt_templates",
            template_file: str = "diagnosis_code.j2",
            name: str = "DiagnosisCodeAgent"
    ):
        """
        :param icd_dict: Dict {normalized diagnosis_name: ICD-10 code}
        :param llm: LLMInterface for additional mapping if needed
        :param prompt_templates_dir: Directory for jinja2 prompt templates
        :param template_file: Filename for jinja2 prompt
        :param name: Name for agent tracing/logging
        """
        super().__init__(name)
        self.icd_dict = icd_dict
        self.icd_names = list(icd_dict.keys())
        self.llm = llm
        self.prompt_env = Environment(loader=FileSystemLoader(prompt_templates_dir))
        self.prompt_template: Template = self.prompt_env.get_template(template_file)

    @staticmethod
    def normalize(text: str) -> str:
        """Simplify string for matching: lower, remove extra spaces/symbols."""
        import re
        return re.sub(r'[^a-z0-9 ]', '', text.lower()).strip()

    def find_icd_code(self, diagnosis_name: str, min_ratio: float = 0.75) -> Optional[str]:
        """
        Find the closest ICD-10 code for a diagnosis name.
        :param diagnosis_name: Original diagnosis string
        :param min_ratio: Fuzzy match threshold (0..1)
        :return: ICD-10 code or None
        """
        norm_name = self.normalize(diagnosis_name)
        matches = difflib.get_close_matches(norm_name, self.icd_names, n=1, cutoff=min_ratio)
        if matches:
            return self.icd_dict[matches[0]]
        return None

    def run(
            self,
            diagnoses: List[Dict[str, Any]],
            min_ratio: float = 0.75,
            source: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Main pipeline method.
        Enriches each diagnosis dict with ICD-10 code (key: 'diagnosis_code').

        :param diagnoses: List of diagnosis dicts (already extracted/described, possibly with other fields).
               Must contain at least 'diagnosis_description' (str).
        :param min_ratio: Fuzzy match threshold for code lookup.
        :param source: Source for trace (optional, just for debug/logs).
        :return: List of dicts with new key 'diagnosis_code' (str or None).
        """
        self.reset_trace()
        n = len(diagnoses)
        self.add_trace("start", f"Source: {source}, Diagnoses: {n}")

        # 1. Fuzzy match: Try to assign code for every element
        for elem in tqdm(diagnoses, desc=f"ICD-10 fuzzy coding ({min_ratio=})"):
            desc = elem.get("diagnosis_description", "")
            code = self.find_icd_code(desc, min_ratio=min_ratio)
            elem["diagnosis_code"] = code
            self.add_trace("mapping", f"{desc[:40]} -> {code}")

        # 2. Identify those without code for LLM-based matching
        unknowns = [elem for elem in diagnoses if elem.get("diagnosis_code") is None]
        unknown_names = [elem.get("diagnosis_description", "") for elem in unknowns]

        # 3. LLM-based mapping for unresolved diagnoses
        if unknown_names:
            llm_results, _ = self.filter_and_code_unknown_diagnoses(unknown_names)
            # Map back the LLM results into original dicts
            # llm_results: List[Tuple[icd_code, icd10_name, original_name]]
            mapping = {item[2]: item[0] for item in llm_results if item[0]}  # original_name: icd_code
            for elem in unknowns:
                desc = elem.get("diagnosis_description", "")
                if desc in mapping:
                    elem["diagnosis_code"] = mapping[desc]
                    self.add_trace("llm_mapping", f"{desc[:40]} -> {mapping[desc]}")

        self.add_trace("finish", f"Processed: {len(diagnoses)}")
        return diagnoses

    def filter_and_code_unknown_diagnoses(
            self,
            unknown_diagnoses: List[str]
    ) -> Tuple[List[Tuple[str, str, str]], List[Any]]:
        """
        Use LLM to filter and code diagnoses that fuzzy match could not resolve.
        Returns:
          - relevant: list of (icd_code, icd10_name, original_name)
          - error_responses: raw or unparsed LLM responses (for QA/debug)
        """
        relevant: List[Tuple[str, str, str]] = []
        error_responses: List[Any] = []
        chunk_size = 15  # Prompt size tuning

        with tqdm(range(0, len(unknown_diagnoses), chunk_size), desc="ICD-10 LLM coding") as pbar:
            for i in pbar:
                pbar.set_postfix_str(str(i))
                chunk = unknown_diagnoses[i:i + chunk_size]
                prompt = self.prompt_template.render(diagnoses=chunk)
                raw_response = self.llm.call(prompt=prompt, temperature=0.1, max_tokens=400)
                response = clean_json_response(raw_response["content"])

                try:
                    result = json.loads(response)
                    if (isinstance(result, list) and
                            all(isinstance(row, (list, tuple)) and len(row) == 3 for row in result)):
                        relevant.extend([tuple(row) for row in result])
                    else:
                        error_responses.append({
                            "input_chunk": chunk,
                            "result": result,
                            "raw_response": raw_response
                        })
                except Exception as e:
                    error_responses.append({
                        "input_chunk": chunk,
                        "exception": str(e),
                        "response": response,
                        "raw_response": raw_response
                    })
        return relevant, error_responses


# ==== Example: loading ICD-10 dictionary from text file ====
def load_icd10_dict(filepath: str) -> Dict[str, str]:
    """
    Load ICD-10 dictionary from text file with fixed-width columns.
    :return: {normalized name: icd_code}
    """
    icd_dict = {}
    with open(filepath, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            code = line[6:11].strip()
            name = line[14:68].strip()
            if name[:2] in ("0 ", "1 "):
                name = name[2:]
            if code and name:
                icd_dict[name.lower()] = code
    return icd_dict


# ==== Example of usage ====
if __name__ == "__main__":
    import os
    from pprint import pprint
    from dotenv import load_dotenv
    from core.utils import load_json, save_json

    load_dotenv()
    SOURCE = "Easy Paediatrics.pdf"

    API_KEY = os.getenv("API_KEY_OPENAI")
    MODEL = "gpt-3.5-turbo"  # "gpt-3.5-turbo" or "gpt-4o"

    MIN_RATIO = 0.7

    DATA_DIR = "../data"
    DIAGNOSES_FILE = SOURCE.replace(".pdf", ".json")
    ICD10_PATH = r"D:\PycharmMedProjects\MedReader\data\icd10cm-order-Jan-2021.txt"

    diagnoses_path = os.path.join(DATA_DIR, DIAGNOSES_FILE)
    diagnoses_ = load_json(diagnoses_path)  # List[Dict[str, Any]]

    icd_dict = load_icd10_dict(ICD10_PATH)
    llm = LLMInterface(api_key=API_KEY, model=MODEL)

    agent = DiagnosisCodeAgent(icd_dict, llm=llm)
    enriched = agent.run(diagnoses_, min_ratio=MIN_RATIO, source=SOURCE)
    pprint(enriched[:5], width=180)
    save_json(enriched, diagnoses_path)
