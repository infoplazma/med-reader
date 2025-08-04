from typing import List, Iterator, Callable
from ollama import GenerateResponse


SYMPTOM_LIST_TEMPLATE = """
what are the symptoms with "{disease}"? Give a list of all possible symptoms.

"""


def get_symptom_list(disease: str,
                     get_response: Callable[[str], GenerateResponse | Iterator[GenerateResponse]]) -> List[str]:
    prompt = SYMPTOM_LIST_TEMPLATE.format(disease=disease)
    response = get_response(prompt)
    raw_content = response["response"]
    return raw_content
