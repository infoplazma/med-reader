import json
import re
from typing import Dict, Optional
from llama_cpp import Llama
from json_repair import repair_json


def split_on_new_disease(text: str, llm: Llama) -> Dict[str, Optional[object]]:
    """
    Ищет начало описания нового заболевания в тексте. Если найдено — возвращает его имя и позицию.
    """

    prompt = f"""
You are a medical expert analyzing clinical textbook text.

Your task is to identify whether the text starts to describe a **new primary disease or disorder**.
If yes, extract:
- the disease name
- the character index where the disease mention begins and ends
- your confidence score

Respond in this exact JSON format:

If a new disease is found:
{{
  "new_disease": {{
    "disease": "<name>",
    "start_pos": <start character index>,
    "end_pos": <end character index>,
    "confidence": <float from 0.0 to 1.0>
  }}
}}

If no new disease description starts in the text:
{{
  "new_disease": null
}}

TEXT:
{text}
""".strip()

    try:
        llm.reset()
        response = llm(prompt=prompt, max_tokens=512)
        raw = response["choices"][0]["text"]

        json_match = re.search(r"\{\s*\"new_disease\".*?\}", raw, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except json.JSONDecodeError:
                return json.loads(repair_json(json_match.group(0)))
        else:
            return {
                "error": "No valid JSON found",
                "raw_response": raw
            }

    except Exception as e:
        return {
            "error": str(e),
            "raw_response": response["choices"][0]["text"] if "choices" in response else "No response"
        }
