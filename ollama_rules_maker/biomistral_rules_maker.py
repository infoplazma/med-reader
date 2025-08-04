from pprint import pprint
from typing import Iterator
from ollama import Client, GenerateResponse
from core.utils import custom_print
from biomistral_extracted_entities.general import get_symptom_list


# === ⚙️ Модель и текст кейса ===
MODEL_NAME = "biomistral"  # biomistral, med42-gguf
DISEASES = [
    "Chronic obstructive pulmonary disease, unspecified",
    "Ulcerative colitis, unspecified",
    "Obstruction of bile duct",
    "Hepatitis A without hepatic coma"
            ]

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


for disease in DISEASES:
    symptoms = {}
    print(f"{disease.upper()}:")
    symptom_list = get_symptom_list(disease, get_response)
    custom_print("symptom_list:", symptom_list)
