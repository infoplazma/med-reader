from typing import Iterator
from ollama import Client, GenerateResponse
from core.utils import custom_print, load_json, save_json
from med42_extracted_entities.normalizer import (is_disease,
                                                 is_diagnosis,
                                                 is_relation,
                                                 get_normalized_symptom_values,
                                                 explain_relation, make_note)


# === ⚙️ Модель и текст кейса ===
MODEL_NAME = "med42-gguf"  # biomistral, med42-gguf
RE_FILE_PATH = "../data/entity_relation/symptom_diagnoses.json"
NEW_RE_FILE_PATH = "../data/entity_relation/new_symptom_diagnoses.json"
ERROR_FILE_PATH = "../data/entity_relation/error_01.json"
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


error_list = load_json(ERROR_FILE_PATH)
for row in error_list:
    symptom, diagnosis, msg = row.values()

    is_disease_ = is_disease(diagnosis, get_response)
    print(f"\nDisease '{diagnosis}':", is_disease_)
    is_diagnosis_ = is_diagnosis(diagnosis, get_response)
    print(f"Diagnosis '{diagnosis}':", is_diagnosis_)
    # is_relation_ = is_relation(symptom, diagnosis, get_response)
    # print(f"\nRelation '{symptom}' and '{diagnosis}':", is_relation_)
    # custom_print("\nError response:", msg)
    # explanation = explain_relation(symptom, diagnosis, get_response, is_relation_, size="short")
    # custom_print(f"\nExplanation of relation '{symptom}' and '{diagnosis}':", explanation, is_line=False)
    note = make_note(diagnosis, get_response)
    custom_print(f"\nNote '{diagnosis}':", note)
    #
    # if is_relation_:
    #     value_list = get_normalized_symptom_values(symptom, diagnosis, msg, get_response)
    #     custom_print(f"\nNormalized '{symptom}' '{diagnosis}':", value_list, is_line=False)

    print("="*90)
