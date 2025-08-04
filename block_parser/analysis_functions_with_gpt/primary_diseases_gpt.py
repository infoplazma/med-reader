import openai
import json
from typing import List, Dict


def identify_primary_diseases_gpt3(llm_text: str, model: str = "gpt-3.5-turbo") -> List[Dict[str, object]]:
    """
    Отправляет предварительно структурированный текст в GPT-3.5 API и извлекает заболевания.
    """
    system_prompt = (
        "You are a medical information extractor. Your job is to find all primary diseases or disorders described "
        "in detail in a structured medical text. Each disease starts with a heading followed by a description. "
        "Only return diseases that have detailed content (not brief mentions)."
    )

    user_prompt = f"""
Below is a list of disease sections extracted from a medical textbook page.

Each disease looks like:
[0] DISEASE NAME:
<detailed medical description>

Return a JSON list of diseases like this:
[
  {{
    "disease": "Disease name",
    "section_index": 0,
    "confidence": 0.95
  }},
  ...
]

Only include diseases that have significant description.

TEXT:
{llm_text}
""".strip()

    try:
        response = openai.ChatCompletion.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0,
            max_tokens=1000,
        )

        reply = response.choices[0].message["content"]
        # Попробуем извлечь JSON
        json_start = reply.find("[")
        json_data = json.loads(reply[json_start:])
        return json_data

    except Exception as e:
        return [{"error": str(e)}]
