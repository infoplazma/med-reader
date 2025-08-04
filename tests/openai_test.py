import json
from openai import OpenAI
from core.utils import clean_json_response, custom_print

MODEL = "llama3-med42-8b"

client = OpenAI(
    base_url="http://localhost:1234/v1",  # URL LM Studio
    api_key="lm-studio"  # фиктивный ключ (не проверяется)
)

prompt = """
What types of cough are there with a cold?
Issue as varied a quantity as possible.

Return a JSON like:
[{{"type": "...", "description": "..."}}, ...]
        
Output only JSON, no extra text
"""

# response = client.chat.completions.create(
#     model=MODEL,  # или "lmstudio-community/your-model"
#     messages=[
#         {"role": "system", "content": "You are a helpful medical assistant."},
#         {"role": "user", "content": "What types of \"Runny nose\" are there with a Adenovirus infection in JSON. Output only JSON, no extra text"}
#     ],
#     temperature=0,
#     max_tokens=1000,
#     top_p=0.5
# )
#
# print(response.choices[0].message.content)
# print("="*160)

# Запрос на генерацию с потоковой передачей
stream = client.chat.completions.create(
    model=MODEL,  # замените на вашу модель
    messages=[
        {"role": "system", "content": "You are a helpful medical assistant."},
        {"role": "user", "content": prompt}
    ],
    stream=True,
    temperature=0.7,
    top_p=0.9,
    max_tokens=500
)

# Обработка чанков
print("🧠 Response:")
raw_content = ""
for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
        raw_content += chunk.choices[0].delta.content

print("\n✅ Done.")
try:
    parsed_content = json.loads(raw_content)
    custom_print("\nparsed_content:", parsed_content, is_line=False)
except Exception as e:
    print(f"⚠️ Fallback for due to error:", e)
    custom_print("\nraw_content:", raw_content, is_line=False)

