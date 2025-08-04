from typing import Iterator
from ollama import Client, GenerateResponse
from core.utils import custom_print, save_json
from med42_extracted_entities.general import get_symptom_list, get_test_list, get_diagnosis_list, get_symptom_dtype
from data.children_diseases_300_icd10_icd11 import extract_disease_names


# === ⚙️ Модель и текст кейса ===
MODEL_NAME = "med42-gguf"  # biomistral, med42-gguf
DISEASES = [
    "Chronic obstructive pulmonary disease, unspecified",
    "Ulcerative colitis, unspecified",
    "Obstruction of bile duct",
    "Hepatitis A without hepatic coma"
            ]
RE_FILE_PATH = "../data/entity_relation/symptom_diagnoses.json"

DISEASES = extract_disease_names()
RE_FILE_PATH = "../data/entity_relation/children_300_symptom_diagnoses.json"
client = Client(host='http://localhost:11434')


def get_response(prompt: str) -> GenerateResponse | Iterator[GenerateResponse]:
    return client.generate(
            model=MODEL_NAME,
            prompt=prompt,
            options={
                "temperature": 0.0,
                "num_predict": 10000,
            }
        )


symptoms = set()
for disease in DISEASES:
    print(f"{disease.title()}:")
    symptom_list = get_symptom_list(disease, get_response)
    symptoms.update(symptom_list)
    custom_print("symptoms:", symptoms)

symptom_diagnoses_re = dict()
symptoms = set([symptom.capitalize() for symptom in symptoms])
for symptom in sorted(symptoms):
    print(f"{symptom}:")
    diagnosis_list = get_diagnosis_list(symptom, get_response)
    dtype = get_symptom_dtype(symptom, get_response)
    symptom_diagnoses_re[symptom] = {"diseases": sorted(diagnosis_list), "dtype": dtype}
    custom_print("symptom_diagnoses:", symptom_diagnoses_re)

save_json(symptom_diagnoses_re, RE_FILE_PATH)
