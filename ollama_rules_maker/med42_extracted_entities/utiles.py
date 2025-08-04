import json
from typing import Any, Callable, Iterator
from ollama import Client, GenerateResponse
from core.utils import clean_json_response


def get_response(client: Client, model: str, prompt: str) -> GenerateResponse | Iterator[GenerateResponse]:
    return client.generate(
            model=model,
            prompt=prompt,
            options={
                "temperature": 0.0,
                "num_predict": 10000,
            }
        )


def process_prompt(prompt, get_response_fn: Callable[[str], GenerateResponse | Iterator[GenerateResponse]]) -> Any:
    response = get_response_fn(prompt)
    raw_content = response["response"]
    cleaned_content = clean_json_response(raw_content)
    try:
        return json.loads(cleaned_content)
    except json.JSONDecodeError as e:
        print(f"Не удалось распарсить JSON: {e}")
        print(f"raw_content:\n{raw_content}")
        return None
