import pandas as pd
import os
import re

# --- Пути к файлам ---
DIR = r"D:\med_db\SnomedCT_ManagedServiceUS_PRODUCTION_US1000124_20250301T120000Z\Snapshot\Terminology"
DESCRIPTIONS_FILE = os.path.join(DIR, 'sct2_Description_Snapshot-en_US1000124_20250301.txt')
RELATIONSHIPS_FILE = os.path.join(DIR, 'sct2_Relationship_Snapshot_US1000124_20250301.txt')

CLINICAL_FINDING_ID = '404684003'
IS_A_RELATIONSHIP_TYPE = '116680003'


class DiseaseConceptFinder:
    def __init__(self, descriptions_file: str, relationships_file: str):
        try:
            print(f"Reading description file... '{os.path.abspath(descriptions_file)}'")
            self.descriptions_df = pd.read_csv(descriptions_file, sep='\t', dtype=str)

            print(f"Reading relationships file... '{os.path.abspath(relationships_file)}'")
            self.relationships_df = pd.read_csv(relationships_file, sep='\t', dtype=str)
        except FileNotFoundError as e:
            print(f"Ошибка: {e}")
            raise

    def is_descendant_of(self, child_id: str, target_parent_id: str) -> bool:
        visited = set()
        stack = [child_id]

        while stack:
            current = stack.pop()
            if current == target_parent_id:
                return True
            if current in visited:
                continue
            visited.add(current)

            parents = self.relationships_df[
                (self.relationships_df['active'] == '1') &
                (self.relationships_df['typeId'] == IS_A_RELATIONSHIP_TYPE) &
                (self.relationships_df['sourceId'] == current)
                ]['destinationId'].tolist()

            stack.extend(parents)

        return False

    def __call__(self, disease_name: str):
        """
        Поиск conceptId по названию + определение семантического тега и принадлежности к Clinical finding / Disease.

        Returns:
            dict: conceptId, term, typeId, semanticTag, semanticTagId,
                  isClinicalFinding, isDisease
        """
        try:
            # 0. Подготовка паттерна (поиск слова как самостоятельного, а не части других слов)
            pattern = rf"\b{re.escape(disease_name)}\b\s*\(.*\)"

            # 1. Ищем FSN с точным шаблоном
            matching_descriptions = self.descriptions_df[
                (self.descriptions_df['active'] == '1') &
                (self.descriptions_df['typeId'] == '900000000000003001') &
                (self.descriptions_df['term'].str.contains(pattern, case=False, regex=True, na=False))
                ][['conceptId', 'term', 'typeId']].drop_duplicates(subset=['conceptId', 'term'])

            # 2. Если не нашли — fallback на str.contains (широкий поиск)
            if matching_descriptions.empty:
                matching_descriptions = self.descriptions_df[
                    (self.descriptions_df['active'] == '1') &
                    (self.descriptions_df['term'].str.contains(disease_name, case=False, na=False)) &
                    (self.descriptions_df['typeId'] == '900000000000003001')
                    ][['conceptId', 'term', 'typeId']].drop_duplicates(subset=['conceptId', 'term'])

            # 3. Если всё ещё пусто — пробуем синонимы
            if matching_descriptions.empty:
                matching_descriptions = self.descriptions_df[
                    (self.descriptions_df['active'] == '1') &
                    (self.descriptions_df['term'].str.contains(disease_name, case=False, na=False)) &
                    (self.descriptions_df['typeId'] == '900000000000013009')
                    ][['conceptId', 'term', 'typeId']].drop_duplicates(subset=['conceptId'])

            if matching_descriptions.empty:
                return {"error": f"Заболевание или симптом '{disease_name}' не найден."}

            # 4. Точное совпадение FSN
            exact_match = matching_descriptions[
                matching_descriptions['term'].str.lower() == f"{disease_name.lower()} (disorder)"
                ]

            if not exact_match.empty:
                result = exact_match.iloc[0]
            else:
                result = matching_descriptions.sort_values(by='term', key=lambda x: x.str.len()).iloc[0]

            # 5. Semantic tag
            semantic_tag = self.extract_semantic_tag(result['term'])
            semantic_tag_id = self.get_semantic_tag_id(semantic_tag)

            # 6. Проверки принадлежности
            is_clinical = (
                    semantic_tag.lower() == 'finding'
                    or self.is_descendant_of(result['conceptId'], CLINICAL_FINDING_ID)
            )
            is_disease = self.is_descendant_of(result['conceptId'], '64572001')

            return {
                "conceptId": result['conceptId'],
                "term": result['term'],
                "typeId": result['typeId'],
                "semanticTag": semantic_tag,
                "semanticTagId": semantic_tag_id,
                "isClinicalFinding": is_clinical,
                "isDisease": is_disease
            }

        except Exception as e:
            return {"error": f"Ошибка: {e}"}

    @staticmethod
    def extract_semantic_tag(term: str) -> str:
        """
        Извлекает семантический тег из FSN, например '(disorder)', '(finding)'
        """
        match = re.search(r"\(([^)]+)\)$", term)
        return match.group(1) if match else "unknown"

    @staticmethod
    def get_semantic_tag_id(semantic_tag: str) -> str:
        """
        Возвращает conceptId по семантическому тегу (если известен).
        """
        tag_map = {
            'disorder': '64572001',
            'finding': '404684003',
            'symptom': '418799008',
            'procedure': '71388002',
            'situation': '243796009',
            'observable entity': '363787002',
            'specimen': '123038009',
            'body structure': '123037004',
            'organism': '410607006',
            'substance': '105590001',
            'product': '410607006',
            'regime/therapy': '277132007',
            'attribute': '246061005',
            'environment': '276339004',
            'physical object': '260787004',
            'qualifier value': '362981000',
            'record artifact': '419891008',
            'event': '272379006',
            'situation with explicit context': '243796009'
        }
        return tag_map.get(semantic_tag.lower(), "unknown")


# Пример использования
if __name__ == "__main__":
    CONCEPT_NAMES = [
        # Заболевания
        "Pneumonia",
        "Diabetes mellitus",
        "diabetes",
        "Hypertension",
        "Asthma",
        "Myocardial infarction",
        "Tuberculosis",
        "Chronic kidney disease",
        "Parkinson's disease",
        "Stroke",
        "COVID-19",

        # Симптомы
        "Cough",
        "Fever",
        "Chest pain",
        "Shortness of breath",
        "Nausea",
        "Vomiting",
        "vomiting",
        "Headache",
        "Fatigue",
        "Dizziness",
        "Abdominal pain"
    ]

    finder = DiseaseConceptFinder(DESCRIPTIONS_FILE, RELATIONSHIPS_FILE)
    print("-" * 160)
    for concept_name in CONCEPT_NAMES:
        result = finder(concept_name)
        print(f"Название консепта: {concept_name}")
        print("Результат:", result, "\n")

