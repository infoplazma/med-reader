import json
from typing import Any, List, Iterator, Callable, Literal
from ollama import GenerateResponse
from core.utils import clean_json_response


IS_DISEASE_TEMPLATE = """
Give an answer about this word "{disease}" is a medical name for a disease or diagnosis in two gradations 
"Yes" or "No" in the form of JSON list.
Example answer:
```
["Yes"]
```
or
Example answer:
```
["No"]
```
Output **only JSON**, no extra text
"""

IS_DIAGNOSIS_TEMPLATE = """
Give an answer about this word "{diagnosis}" is a medical name for a diagnosis in two gradations 
"Yes" or "No" in the form of JSON list.
Example answer:
```
["Yes"]
```
or
Example answer:
```
["No"]
```
Output **only JSON**, no extra text
"""


IS_RELATION_TEMPLATE = """
Give an answer about the relation between the symptom "{symptom}" and the disease "{disease}" in two gradations 
"Yes" or "No" in the form of JSON list.
Example answer:
```
["Yes"]
```
Output **only JSON**, no extra text
"""

POS_EXPLANATION_RELATION_TEMPLATE = """
Give an {size} explanation why the symptom "{symptom}" is associated with the disease "{disease}"
"""

NEG_EXPLANATION_RELATION_TEMPLATE = """
Give an {size} explanation why the symptom "{symptom}" is not associated with the disease "{disease}"
"""

NOTE_TEMPLATE = """
Give a note on the disease "{disease}". No more than three phrases.
"""


def is_disease(disease: str, get_response: Callable[[str], GenerateResponse | Iterator[GenerateResponse]]) -> bool:
    prompt = IS_DISEASE_TEMPLATE.format(disease=disease)
    res = process_prompt(prompt, get_response)
    if isinstance(res, list):
        if res[0] == "Yes":
            return True
        elif res[0] == "No":
            return False
    raise ValueError(f"Неизвестный ответ {res=}")


def is_diagnosis(diagnosis: str, get_response: Callable[[str], GenerateResponse | Iterator[GenerateResponse]]) -> bool:
    prompt = IS_DIAGNOSIS_TEMPLATE.format(diagnosis=diagnosis)
    res = process_prompt(prompt, get_response)
    if isinstance(res, list):
        if res[0] == "Yes":
            return True
        elif res[0] == "No":
            return False
    raise ValueError(f"Неизвестный ответ {res=}")


def is_relation(symptom: str,
                disease: str,
                get_response: Callable[[str], GenerateResponse | Iterator[GenerateResponse]]) -> bool:
    relation = get_answer(symptom, disease, IS_RELATION_TEMPLATE, get_response)
    if isinstance(relation, list):
        if relation[0] == "Yes":
            return True
        elif relation[0] == "No":
            return False
    raise ValueError(f"Неизвестный ответ {relation=}")


def explain_relation(symptom: str,
                     disease: str,
                     get_response: Callable[[str], GenerateResponse | Iterator[GenerateResponse]],
                     is_relation_: bool = None,
                     size: Literal['short', 'plain', 'normal', 'detailed'] = '') -> str:
    if is_relation_ is None:
        is_relation_ = is_relation(symptom, disease, get_response)
    if is_relation_:
        prompt = POS_EXPLANATION_RELATION_TEMPLATE.format(symptom=symptom, disease=disease, size=size)
    else:
        prompt = NEG_EXPLANATION_RELATION_TEMPLATE.format(symptom=symptom, disease=disease, size=size)
    response = get_response(prompt)
    return response["response"]


def make_note(disease: str, get_response: Callable[[str], GenerateResponse | Iterator[GenerateResponse]]) -> str:
    prompt = NOTE_TEMPLATE.format(disease=disease)
    response = get_response(prompt)
    return response["response"]


def get_answer(symptom: str,
               disease: str,
               template: str,
               get_response: Callable[
                   [str], GenerateResponse | Iterator[GenerateResponse]]) -> List[str]:
    prompt = template.format(symptom=symptom, disease=disease)
    return process_prompt(prompt, get_response)


VALUES_NORMALIZER_TEMPLATE = """
If the text:
```
{text}
```
contains a list of possible values for a symptom "{symptom}" of a disease "{disease}", then provide it as a 
list, or an empty list.
Output **only JSON**, no extra text
"""


def get_normalized_symptom_values(symptom: str,
                                  disease: str,
                                  text: str,
                                  get_response: Callable[
                                      [str], GenerateResponse | Iterator[GenerateResponse]]) -> List[str]:

    if text:
        prompt = VALUES_NORMALIZER_TEMPLATE.format(symptom=symptom, disease=disease, text=text)
        res = process_prompt(prompt, get_response)
        if res and isinstance(res, dict | list):
            if isinstance(res, dict) and 'values' in res:
                return res['values']
            elif isinstance(res, list):
                return res
    return None


def process_prompt(prompt, get_response: Callable[[str], GenerateResponse | Iterator[GenerateResponse]]) -> Any:
    response = get_response(prompt)
    raw_content = response["response"]
    cleaned_content = clean_json_response(raw_content)
    try:
        return json.loads(cleaned_content)
    except json.JSONDecodeError as e:
        print(f"Не удалось распарсить JSON: {e}")
        print(f"raw_content:\n{raw_content}")
        return None
