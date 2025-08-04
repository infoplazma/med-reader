from typing import Iterator
from ollama import Client, GenerateResponse
from core.utils import create_local_logger, custom_print, load_json
from med42_extracted_entities.rules import make_diagnosis, get_diagnosis_prob


logger = create_local_logger()
# === ⚙️ Модель и текст кейса ===
MODEL_NAME = "med42-gguf"  # biomistral, med42-gguf

FILE_PATH = "../data/entity_relation/rules.json"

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


rules = load_json(FILE_PATH, logger)
# custom_print("RULES:", rules, )

for disease, disease_data in rules.items():
    obs = {}
    for rule in disease_data['rules']:
        print(rule)
        obs = rule
        custom_print(f"{disease}:", obs, width=160, is_line=False)
        diagnosis = make_diagnosis(obs, get_response)
        print(f"{diagnosis = }")
        prob = get_diagnosis_prob(disease, obs, get_response)
        print(f"{prob = }\n")
    print("="*160)
