import json
from typing import List, Dict, Iterator, Callable
from ollama import GenerateResponse
from core.utils import clean_json_response

SYMPTOM_LIST_TEMPLATE = """
You are an experienced doctor. 
There is a list of symptoms:
```
{symptom_list}
``` 
for diagnosis "{disease}". Create JSON object that specifies the symptom and its possible values in the form of a list, 
which it can take when making a given diagnosis. If the symptom is characterized by numerical values, 
then indicate the range from minimum to maximum [min, max], if a symptom is defined by categorical values, 
then a list of these categories. Values cannot be an empty list, if there is no value then set the values ["Yes"]. 
The object contains only symptoms from the provided list, for example:
```json
{{"Cough": ["Persistent and productive with mucus", "Dry"], "Wheezing": ["Audible during exhalation", "Strong, at night"], "Fever": [37.5, 42], "Chills": ["Yes"]}}
```
Output **only JSON**, no extra text
"""


def get_symptom_value_list(disease: str,
                           symptom_list: List[str],
                           get_response: Callable[[str],
                                                  GenerateResponse | Iterator[GenerateResponse]]) -> Dict[str, int]:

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
You are an experienced doctor. 
There is a list of symptoms:
```
{test_list}
``` 
for diagnosis "{disease}". Create JSON object that specifies the test and its possible values in the form of a list, 
which it can take when making a given diagnosis. If the test is characterized by numerical values, 
then indicate the range from minimum to maximum [min, max], if a test is defined by categorical values, 
then a list of these categories. Values cannot be an empty list, if there is no value then set the values ["Yes"]. 
The object contains only tests from the provided test list, for example:
```json
{{"Blood tests Hemoglobin": [120, 170], "Blood tests Leukocytes": [4, 9], "Blood tests Glucose": [3.3, 5.5], 
"Chest X-ray": ["Normal result", "Pathological changes", "Pulmonary pathologies"], "Stool tests Occult blood": ["Yes"]}}
```
Output **only JSON**, no extra text
"""


def get_test_value_list(disease: str,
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