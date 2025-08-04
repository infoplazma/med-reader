import json
from typing import Tuple, List, Iterator, Callable
from ollama import GenerateResponse
from core.utils import clean_json_response


SYMPTOM_LIST_TEMPLATE = """
what are the symptoms with "{disease}"? Give a list of all possible symptoms,
example:
```json
["Shortness of breath", "Coughing", "Fever"]
```
Output **only JSON**, no extra text
"""


def get_symptom_list(disease: str,
                     get_response: Callable[[str], GenerateResponse | Iterator[GenerateResponse]]) -> List[str]:
    prompt = SYMPTOM_LIST_TEMPLATE.format(disease=disease)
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
what are the tests with "{disease}"? Give a list of all possible tests,
example:
```json
["Shortness of breath", "Coughing", "Fever"]
```
Output **only JSON**, no extra text
"""


def get_test_list(disease: str,
                  get_response: Callable[[str], GenerateResponse | Iterator[GenerateResponse]]) -> List[str]:
    prompt = TEST_LIST_TEMPLATE.format(disease=disease)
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


DIAGNOSIS_LIST_TEMPLATE = """
What diagnoses is associated with the symptom "{symptom}"? Give a list of all possible diagnoses,
example:
```json
["Flu", "Cold", "Bacterial Rhinosinusitis"]
```
Output **only JSON**, no extra text
"""


def get_diagnosis_list(symptom: str,
                       get_response: Callable[[str], GenerateResponse | Iterator[GenerateResponse]]) -> List[str]:
    prompt = DIAGNOSIS_LIST_TEMPLATE.format(symptom=symptom)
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


SYMPTOM_DTYPE_TEMPLATE = """
What data type does the symptom "{symptom}" belong to? Numeric or categorical? And in what units is it measured, 
if it is a numeric type? Give the answer as JSON object.,
example for fever (numeric):
```json
{{'type': 'numeric', 'unit': 'degrees Fahrenheit'}}
```

example for cough (categorical):
```json
{{'type': 'categorical', 'unit': 'string'}}
```

Output **only JSON**, no extra text
"""


def get_symptom_dtype(symptom: str,
                      get_response: Callable[[str], GenerateResponse | Iterator[GenerateResponse]]) -> List[str]:
    prompt = SYMPTOM_DTYPE_TEMPLATE.format(symptom=symptom)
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


SYMPTOM_CATEGORICAL_VALUE_LIST_TEMPLATE = """
Provide a list of all possible values of the symptom "{symptom}" for the disease "{disease}".
The list of values may include descriptions of severity or type.
If there are no suitable values of "{symptom}", then output a list with one value ["Yes"]; if this "{symptom}" has little effect 
on the "{disease}", then output a list with one such value ["Weak influence"], If there is no effect on the diagnosis, then ["No effect"]
The list of values cannot be empty.
Conditional example for symptom "Rectal Bleeding" for conditional disease "Crohn's Disease":
```json
['bright red blood', 'dark red blood', 'black tarry stools', 'occasional streaks of blood']
```
If there are any explanation or/and note, output JSON objects like this form:
```json
{{values: [...], explanation: "...", note: "..."}}
```

Output **only JSON**, no extra text
"""

SYMPTOM_NUMERIC_VALUE_LIST_TEMPLATE = """
Provide how symptom "{symptom}" manifests itself in disease "{disease}", specify the range of 
change of min. and max. values [min, max] in units of {unit}.
Conditional example for fever in degrees Celsius for conditional disease:
```json
[39.5, 43]
```
Output **only JSON**, no extra text
"""


def get_symptom_value_list(symptom: str,
                           disease: str,
                           dtype: dict,
                           get_response: Callable[[str], GenerateResponse | Iterator[GenerateResponse]]) -> Tuple[bool, List[str] | str]:

    if "type" not in dtype:
        return False, None, f"Не корректный {dtype=} для {symptom=} {disease=}"

    if dtype["type"] == "categorical":
        prompt = SYMPTOM_CATEGORICAL_VALUE_LIST_TEMPLATE.format(symptom=symptom, disease=disease)
    elif dtype["type"] == "numeric":
        prompt = SYMPTOM_CATEGORICAL_VALUE_LIST_TEMPLATE.format(symptom=symptom, disease=disease, unit=dtype["unit"])
    else:
        msg = f"Не корректный {dtype=} для {symptom=} {disease=}"
        print(msg)
        return False, None, msg

    response = get_response(prompt)
    raw_content = response["response"]
    cleaned_content = clean_json_response(raw_content)
    try:
        return True, json.loads(cleaned_content), None
    except json.JSONDecodeError as e:
        print(f"Не удалось распарсить JSON: {e}")
        print(f"Тип cleaned_content: {type(cleaned_content)}")
        print(raw_content)
        # print(f"raw_content: {repr(raw_content)}")
        return False, raw_content, e
