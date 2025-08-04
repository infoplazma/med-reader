from pprint import pprint
from typing import Iterator
from ollama import Client, GenerateResponse
from core.utils import create_local_logger, custom_print, save_json
from med42_extracted_entities.general import get_symptom_list, get_test_list
from med42_extracted_entities.significance import get_significance_symptom_list, get_significance_test_list
from med42_extracted_entities.ordering import get_order_symptom_list, get_order_test_list
from med42_extracted_entities.value_list import get_symptom_value_list, get_test_value_list
from med42_extracted_entities.rules import get_rules, get_rules_with_symptoms_and_tests


logger = create_local_logger()
# === ⚙️ Модель и текст кейса ===
MODEL_NAME = "med42-gguf"  # biomistral, med42-gguf
DISEASES = [
    "Chronic obstructive pulmonary disease, unspecified",
    "Ulcerative colitis, unspecified",
    "Obstruction of bile duct",
    "Hepatitis A without hepatic coma"
            ]
MIN_PROB = 0.9
MAX_PROB = 1.0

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


rule_obj = {}

for disease in DISEASES:
    disease = disease.capitalize()
    symptom_value_list, test_value_list, rules, full_rules = None, None, None, None
    symptoms = {}
    print(f"{disease}:")
    symptom_list = get_symptom_list(disease, get_response)
    custom_print("symptom_list:", symptom_list)
    test_list = get_test_list(disease, get_response)
    custom_print("test_list:", test_list)
    # По степени важности
    # if symptom_list:
    #     significance_symptom_list = get_significance_symptom_list(disease, symptom_list, get_response)
    #     custom_print("significance_symptom_list:", significance_symptom_list)
    # if test_list:
    #     significance_test_list = get_significance_test_list(disease, test_list, get_response)
    #     custom_print("significance_test_list:", significance_test_list)
    # # В порядке установки
    # if symptom_list:
    #     order_symptom_list = get_order_symptom_list(disease, symptom_list, get_response)
    #     custom_print("order_symptom_list:", order_symptom_list)
    # if test_list:
    #     order_test_list = get_order_test_list(disease, test_list, get_response)
    #     custom_print("order_test_list:", order_test_list)
    # Значения
    if symptom_list:
        symptom_value_list = get_symptom_value_list(disease, symptom_list, get_response)
        custom_print("symptom_value_list:", symptom_value_list)
    if test_list:
        test_value_list = get_test_value_list(disease, symptom_list, get_response)
        custom_print("test_value_list:", test_value_list)
    # Правила
    if symptom_value_list:
        rules = get_rules(disease, symptom_value_list, get_response, min_prob=0.8, max_prob=1, n_rules=7)
        custom_print("rules:", rules)
    if symptom_value_list and test_value_list:
        full_rules = get_rules_with_symptoms_and_tests(disease, symptom_value_list, test_value_list, get_response, n_rules=3)
        custom_print("\nfull rules:", full_rules)
    print("-" * 120)
    rule_obj[disease] = {"symptom_values": symptom_value_list,
                         "test_values": test_value_list,
                         "rules": rules,
                         "full_rules": full_rules}

    save_json(rule_obj, FILE_PATH, logger)
