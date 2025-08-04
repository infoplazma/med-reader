import json
from typing import List, Dict
from llama_cpp import Llama
from json_repair import repair_json


def extract_diseases_from_text(text: str, llm: Llama) -> List[Dict]:
    prompt = f"""
You are a medical language model. From the following clinical text, extract all diseases or disorders mentioned.
For each one, include:
- "disease": the name of the disease
- "confidence": your confidence (float between 0.0 and 1.0)
- "start_pos": character index where the disease mention begins
- "end_pos": character index where it ends

TEXT:
{text}

Respond list only in this JSON format:
[
  {{
    "disease": "<name>",
    "confidence": 0.0 - 1.0,
    "start_pos": int,
    "end_pos": int
  }},
  ...
]
    """.strip()

    # Генерация ответа
    response = llm(prompt=prompt, max_tokens=768)
    result_text = response["choices"][0]["text"].strip()

    # Попытка разобрать JSON
    try:
        return json.loads(result_text)
    except json.JSONDecodeError as e:
        # Автообертка в список, если LLM вернула объекты по запятой
        fixed = result_text.strip()
        if fixed.startswith("{") and "}," in fixed:
            fixed = f"[{fixed}]"  # обернём как список

        # Попробуем снова
        try:
            return json.loads(fixed)
        except json.JSONDecodeError:
            return [{
                "error": f"Failed to parse JSON: {e}",
                "raw": result_text,
                "repaired_json": repair_json(result_text)
            }]
