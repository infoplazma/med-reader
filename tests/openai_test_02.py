from openai import OpenAI

MODEL = "llama3-med42-8b"
# Настройка подключения
client = OpenAI(
    base_url="http://localhost:1234/v1",  # для LM Studio (или https://api.openai.com/v1 для OpenAI)
    api_key="lm-studio"  # или "sk-..." если используешь OpenAI
)

# Вводные данные
disease = "Pneumonia"
symptom = "Cough"

# Промпт
prompt = f"""
You are a clinical assistant with expertise in disease progression.

Given a disease and a symptom, generate a structured JSON object that describes:

1. On which day of illness the symptom typically appears (relative to disease onset).
2. The possible qualitative (categorical) values of the symptom, if any.
3. The possible quantitative (numerical) values of the symptom, with a min–max range, if applicable.
4. The usual duration of the symptom (in hours or days).

Please return only valid and compact JSON with the following format:

{{
  "symptom": "{symptom}",
  "disease": "{disease}",
  "onset_day": <INTEGER>,
  "qualitative_values": [ "<value1>", "<value2>" ],
  "quantitative_range": {{
    "unit": "<unit>",
    "min": <number>,
    "max": <number>
  }},
  "duration": "<value + unit>"
}}

Do not include explanations or formatting outside the JSON.
"""

# Отправка запроса
response = client.chat.completions.create(
    model=MODEL,  # или "gpt-4"/"gpt-3.5-turbo" для OpenAI
    messages=[
        {"role": "user", "content": prompt}
    ],
    temperature=0.7,
    max_tokens=500
)

# Вывод результата
content = response.choices[0].message.content
print("🧠 JSON Output:\n", content)
