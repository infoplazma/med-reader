import json
from typing import List, Dict, Iterator, Callable
from ollama import GenerateResponse
from core.utils import clean_json_response
from .utiles import process_prompt

SYMPTOM_RULES_TEMPLATE = """
You are an experienced doctor who, based on JSON object of symptoms and variations of their values:
```json
{symptom_value_list}
```
must write several rules (no more than {n_rules}) in the form of JSON list for making a diagnosis "{disease}" with a given 
range of probability [{min_prob}, {max_prob}]. Each rule is an object with a combination of symptoms and their possible 
values in the form of a list of these values. The list of values cannot be empty. 
The rule object must only contain symptoms and their values from the provided JSON object, the rules must not be duplicated and 
must clearly define the diagnosis with a probability from {min_prob} to {max_prob}. Do not use unnecessary symptoms and 
their values if they will affect the probability of making a diagnosis, for example list of two rules:
```json
[{{"Fever": [37.5, 38], "Dark urine": ["light brown to dark brown"], "Abdominal pain": ["right upper quadrant", "moderate intensity"]}},
{{"Fever": [38, 43], "Dark urine": ["light brown to dark brown"], "Nausea and vomiting": ["frequent"]}}]
```
Output **only JSON**, no extra text
"""

SYMPTOM_RULES_TEMPLATE = """
You are an experienced doctor who, based on JSON object of symptoms and variations of their values:
```json
{symptom_value_list}
```
must write several rules (no more than {n_rules}) in the form of JSON list for making a diagnosis "{disease}". 
Each rule is an object with a combination of symptoms and their possible 
values in the form of a list of these values. The list of values cannot be empty. 
The rule object must only contain symptoms and their values from the provided JSON object, the rules must not be duplicated and 
must clearly define the diagnosis. Do not use unnecessary symptoms if they will affect the accuracy of the diagnosis. 

Here is an example of a list of two rules:
```json
[{{"Fever": [37.5, 38], "Dark urine": ["light brown to dark brown"], "Abdominal pain": ["right upper quadrant", "moderate intensity"]}},
{{"Fever": [38, 43], "Dark urine": ["light brown to dark brown"], "Nausea and vomiting": ["frequent"]}}]
```

Output **only JSON**, no extra text
"""


def get_rules(disease: str,
              symptom_value_list: List[str],
              get_response: Callable[[str], GenerateResponse | Iterator[GenerateResponse]],
              min_prob: float,
              max_prob: float,
              n_rules=5) -> Dict[str, int]:

    prompt = SYMPTOM_RULES_TEMPLATE.format(disease=disease,
                                           symptom_value_list=symptom_value_list,
                                           # min_prob=min_prob,
                                           # max_prob=max_prob,
                                           n_rules=n_rules)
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


SYMPTOM_TEST_RULES_TEMPLATE = """
You are an experienced doctor who, based on JSON object of symptoms and variations of their values:
```json
{symptom_value_list}
```
There is also JSON object of tests and their meanings.
```json
{test_value_list}
```
must write several rules (no more than {n_rules}) in the form of JSON list for making a diagnosis "{disease}". 
Each rule is an object with a combination of symptoms and their possible 
values and also a combination of tests and their possible 
values in the form of a list of these values. The list of values cannot be empty. 
The rule object must only contain symptoms and tests with their values from the provided JSON objects, the rules must not be duplicated and 
must clearly define the diagnosis. Do not use unnecessary symptoms and tests if they will affect the accuracy of the diagnosis. 

Here is an example of a list of two rules:
```json
[{{"Fever": [37.5, 38], "Dark urine": ["light brown to dark brown"], "Abdominal pain": ["right upper quadrant", "moderate intensity"], "Chest X-ray": ["Normal result", "Pathological changes"]}},
{{"Fever": [38, 43], "Dark urine": ["light brown to dark brown"], "Nausea and vomiting": ["frequent"], "Blood tests Hemoglobin": [120, 170]}}]
```

Output **only JSON**, no extra text
"""


def get_rules_with_symptoms_and_tests(disease: str,
                                      symptom_value_list: List[str],
                                      test_value_list: List[str],
                                      get_response: Callable[[str], GenerateResponse | Iterator[GenerateResponse]],
                                      n_rules=5) -> Dict[str, float]:

    prompt = SYMPTOM_TEST_RULES_TEMPLATE.format(disease=disease,
                                                symptom_value_list=symptom_value_list,
                                                test_value_list=test_value_list,
                                                n_rules=n_rules)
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


DIAGNOSIS_MAKER_TEMPLATE = """
Make a diagnosis and its probability based on symptoms:
```
{observation}
```
Here is an example of response:
```
{{'Diagnosis': '...', "Probability": 0.7}}
```
Output **only JSON**, no extra text
"""


def make_diagnosis(observation: dict, get_response: Callable):
    prompt = DIAGNOSIS_MAKER_TEMPLATE.format(observation=observation)
    return process_prompt(prompt, get_response)


DIAGNOSIS_PROBABILITY_TEMPLATE = """
What is the probability of diagnosis "{diagnosis}" based on symptoms:
```
{observation}
```
Give two indicators "probability" and "confidence". Confidence can be one of "high", "medium", "low".

Output **only JSON**, no extra text
"""


def get_diagnosis_prob(diagnosis: str, observation: dict, get_response: Callable):
    prompt = DIAGNOSIS_PROBABILITY_TEMPLATE.format(diagnosis=diagnosis, observation=observation)
    return process_prompt(prompt, get_response)
