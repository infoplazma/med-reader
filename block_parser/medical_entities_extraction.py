import os
import re
import json
import spacy
from typing import Tuple, List, Dict, Any
from tqdm import tqdm
from concept_finder import DiseaseConceptFinder, DESCRIPTIONS_FILE, RELATIONSHIPS_FILE

MODELS = ["en_ner_bc5cdr_md",
          'en_core_med7_lg']


class MedEntitiesExtractor:

    def __init__(self, nlp_model, descriptions_file: str, relationships_file: str):
        # Загрузка модели Med7 для медицинских сущностей
        self.entities = None
        self.finder = DiseaseConceptFinder(descriptions_file, relationships_file)
        try:
            self.nlp = spacy.load(nlp_model)
        except OSError:
            print(f"Модель '{nlp_model}' не найдена. Установите её с помощью: ")
            print(f"python -m spacy download {nlp_model}")
            exit(1)

    def __call__(self, text: str) -> List[Dict[str, Any]]:
        """
        Извлекает медицинские сущности из текста.

        Args:
            text (str): Входной текст из медицинского учебника.

        Returns:
            List[Dict[str, Any]]: Список словарей с сущностями и их атрибутами.
        """
        # Обработка текста моделью
        doc = self.nlp(text)

        # Список для хранения результатов
        self.entities = []

        # Извлечение сущностей
        for ent in tqdm(doc.ents, desc="Medical entities"):
            text = self.clean_text(ent.text)
            info, label = self.define_label(text, ent.label_)
            entity_info = {
                "SCTID": info['conceptId'] if 'conceptId' in info else None,
                "term": info['term'] if 'term' in info else None,
                "text": text,
                "label": label,
                "start": ent.start_char,
                "end": ent.end_char,
                "info": info
            }
            self.entities.append(entity_info)

        return self.entities

    def print_entities(self) -> None:
        """
        Выводит извлечённые сущности в читаемом формате.

        Args:
            entities (List[Dict[str, Any]]): Список извлечённых сущностей.
        """
        if not self.entities:
            print("Сущности не найдены.")
            return

        print("Извлечённые медицинские сущности:")
        for i, ent in enumerate(self.entities, start=1):
            print(f"{i} - Text: {ent['text']}, Term: {ent['term']}, SCTID: {ent['SCTID']}, Type: {ent['label']}, "
                  f"Position: {ent['start']}-{ent['end']}")
            # print(f"\t{ent['info']}")

    def to_json(self, output_path: str = None) -> List[Dict]:
        json_data = []
        for ent in self.entities:
            json_data.append({"origin_text": ent['text'], "term": ent['term'], "sctid": ent['SCTID'],
                             "type": ent['label'], "pos_start": ent['start'], "pos_end": ent['end']})
        if output_path:
            # Сохраняем
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(json_data, f, ensure_ascii=False, indent=2)

            print(f"Результаты сохранены в '{os.path.abspath(output_path)}'")
        return json_data

    def define_label(self, text: str, label: str) -> Tuple[Dict, str]:
        if label == "DISEASE":
            info_ = self.finder(text)
            if "error" in info_:
                label_ = "ERROR"
            elif info_['isDisease']:
                label_ = "DISEASE"
            elif info_['isClinicalFinding']:
                label_ = "SYMPTOM"
            else:
                label_ = info_['semanticTag'].upper()
            return info_, label_
        else:
            return {}, label

    @staticmethod
    def clean_text(text: str) -> str:
        if not text:
            return ""
        cleaned = re.sub(r'[\x00-\x1F\x7F-\x9F]', '', text)  # Удаляем управляющие символы ­
        cleaned = re.sub(r'[^a-zA-Z\s]', '', cleaned)        # Оставляем только буквы и пробелы
        cleaned = re.sub(r'\s+', ' ', cleaned.strip())
        return cleaned if cleaned else ""


# Пример использования
if __name__ == "__main__":
    from pprint import pprint

    MODEL = MODELS[0]
    # Пример текста из медицинского учебника (на английском, так как Med7 работает с английским)
    sample_text = """
    The patient was prescribed Metformin 500 mg twice daily for type 2 diabetes. 
    Insulin therapy was also considered due to elevated HbA1c levels. And fever.
    Fever, ­eadac­e, vomiting, drowsiness, ras­, s­ock, seizures (late), papilloedema 
    (> 18 mont­s) (rare)
    Features of meningeal irritation:
     ­ Headac­e
     ­ P­otop­obia
     ­ Neck stiffness
     ­ Kernig sign (pain on lower leg extension wit­ ­ip flexed)
    Brudzinski sign (involuntary flexion of knees and ­ips wit­ neck flexion) – useful 
    in infants
    """

    extractor = MedEntitiesExtractor(MODEL, DESCRIPTIONS_FILE, RELATIONSHIPS_FILE)

    sample_text = sample_text.replace("­", "h").replace(" ­", "")
    pprint(sample_text)

    # Извлечение сущностей
    extracted_entities = extractor(sample_text)

    # Вывод результатов
    extractor.print_entities()
