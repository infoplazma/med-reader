from typing import Iterator
from ollama import Client, GenerateResponse
from pymongo import MongoClient
from core.utils import custom_print, load_json, save_json
from med42_extracted_entities.general import get_symptom_value_list
from med42_extracted_entities.normalizer import (get_normalized_symptom_values,
                                                 is_relation,
                                                 explain_relation,
                                                 make_note)


# === ⚙️ Модель и текст кейса ===
MODEL_NAME = "med42-gguf"  # biomistral, med42-gguf
RE_FILE_PATH = "../data/entity_relation/children_300_symptom_diagnoses.json"
NEW_RE_FILE_PATH = "../data/entity_relation/new_children_300_symptom_diagnoses.json"
ERROR_FILE_PATH = "../data/entity_relation/error.json"


client = Client(host='http://localhost:11434')
mongo_client = MongoClient("mongodb://localhost:27017/")

db = mongo_client["mydatabase"]
collection = db["symptom_value_list"]


def get_response(prompt: str) -> GenerateResponse | Iterator[GenerateResponse]:
    return client.generate(
            model=MODEL_NAME,
            prompt=prompt,
            options={
                "temperature": 0.0,
                "num_predict": 10000,
            }
        )


symptom_diagnoses_re = load_json(RE_FILE_PATH)
error_list = []

for symptom, data in symptom_diagnoses_re.items():
    print(f"{symptom}:")
    # Поиск документа
    doc = collection.find_one({"symptom": symptom})
    if doc:
        custom_print("✅ Документ уже был создан:", doc)
        continue

    dtype = data["dtype"]
    disease_list = dict()
    for disease in data["diseases"]:
        if is_relation(symptom, disease, get_response):
            success, values, error = get_symptom_value_list(symptom, disease, dtype, get_response)
            if success:
                if isinstance(values, list):
                    values = {"values": values}
                if isinstance(values, dict) and "explanation" not in values:
                    values["explanation"] = explain_relation(symptom, disease, get_response, True, 'plain')
                if isinstance(values, dict) and "note" not in values:
                    values["note"] = make_note(disease, get_response)
                disease_list[disease] = values
            else:
                values = get_normalized_symptom_values(symptom, disease, values, get_response)
                if values:
                    disease_list[disease] = {"values": values,
                                             "explanation": explain_relation(symptom, disease, get_response, True, 'plain'),
                                             "note": make_note(disease, get_response)}
                else:
                    disease_list[disease] = {"raw_content": values, "error": error}
                    error_list.append({"symptom": symptom, "disease": disease, "raw_content": values, "error": error})

    data = {"diseases": disease_list, "dtype": dtype}
    collection.insert_one({"symptom": symptom, "data": data})
    custom_print("symptom data:", data)

if error_list:
    save_json(error_list, ERROR_FILE_PATH)
