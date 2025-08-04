import json
from typing import List, Dict, Iterator, Callable
from ollama import GenerateResponse
from core.utils import clean_json_response

SYMPTOM_LIST_TEMPLATE = """
There is a list of symptoms:
```
{symptom_list}
```
for diagnosis "{disease}". Create JSON object where the importance of the symptom for diagnosis is indicated 
with a coefficient from 0 to 1. The object contains only all symptoms from the provided list, for example:
```json
{{"Cough": 0.9, "Wheezing": 0.4, "Fatigue": 0.3}}
```
Output **only JSON**, no extra text
"""


def get_significance_symptom_list(disease: str,
                                  symptom_list: List[str],
                                  get_response: Callable[[str],
                                                         GenerateResponse | Iterator[GenerateResponse]]) -> Dict[str, float]:

    prompt = SYMPTOM_LIST_TEMPLATE.format(disease=disease, symptom_list=symptom_list)
    response = get_response(prompt)
    raw_content = response["response"]
    cleaned_content = clean_json_response(raw_content)
    try:
        return json.loads(cleaned_content)
    except json.JSONDecodeError as e:
        print(f"Не удалось распарсить JSON: {e}")
        print(f"Тип cleaned_content: {type(cleaned_content)}")
        print(f"cleaned_content: {repr(cleaned_content)}")
        print(f"raw_content: {repr(raw_content)}")
        return []


TEST_LIST_TEMPLATE = """
There is a list of tests:
```
{test_list}
```
for diagnosis "{disease}". Create JSON object where the importance of the test for diagnosis is indicated 
with a coefficient from 0 to 1. The object contains only all tests from the provided list, for example:
```json
{{"Blood tests": 0.9, "Chest X-ray": 0.4}}
```
Output **only JSON**, no extra text
"""


def get_significance_test_list(disease: str,
                                  test_list: List[str],
                                  get_response: Callable[[str],
                                                         GenerateResponse | Iterator[GenerateResponse]]) -> Dict[str, float]:

    prompt = TEST_LIST_TEMPLATE.format(disease=disease, test_list=test_list)
    response = get_response(prompt)
    raw_content = response["response"]
    cleaned_content = clean_json_response(raw_content)
    try:
        return json.loads(cleaned_content)
    except json.JSONDecodeError as e:
        print(f"Не удалось распарсить JSON: {e}")
        print(f"Тип cleaned_content: {type(cleaned_content)}")
        print(f"cleaned_content: {repr(cleaned_content)}")
        print(f"raw_content: {repr(raw_content)}")
        return []