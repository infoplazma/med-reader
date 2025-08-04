# 🧠 MEDICAL NLP PIPELINE: MedLLM + Capybara + JSON Validator using OpenAI client for LM Studio

import json
from openai import OpenAI, Stream
from core.utils import clean_json_response, custom_print

# === STEP 1: Инициализация клиента LM Studio (локального LLM API) ===
client = OpenAI(base_url="http://localhost:1234/v1", api_key="lm-studio")


# === STEP 2: PROMPT MEDICAL MODEL ===
def generate_medical_description(disease_name: str) -> str:
    full_prompt = f"""
    You are a clinical assistant trained in internal medicine and infectious diseases.

    Describe the typical symptoms associated with {disease_name}, including the following for each symptom:
    
    1. Symptom name  
    2. Day of onset (e.g., on day 1 or 2, etc.)  
    3. Duration (e.g., lasting 3-5 days, persistent, short-lived)  
    4. Severity (e.g., mild, moderate, severe)  
    5. Qualitative descriptors (a list of adjectives or descriptive terms that modify the symptom — for example: 
        "dry", "productive", "persistent", "throbbing", "sharp", "burning", "dull", "intermittent", "high-pitched".
⚠️    Do not include names of other symptoms (e.g. vomiting, nausea, abdominal pain). Only include **modifiers** of the current symptom.)
    6. "type": one of ["main", "associated", "rare"] depending on how characteristic this symptom is for the disease
    
    Be specific and concise. Use clinical terminology. Do not provide general explanations or treatment. 
    Only describe symptom characteristics in natural text that a doctor might write in a note, no more than 15 symptoms.
    
    Respond in fluent English in paragraph form.Number the paragraphs and leave a blank line between the paragraphs.
    Example:```
    1. <Paragraph>
    
    2. <Paragraph>
    
    ...
    ```
    
    Example question:  
    What are the most common clinical symptoms and their characteristics in patients with {disease_name}?

    """
    stream = client.chat.completions.create(
        model="llama3-med42-8b",  # локальная модель (например, BioMedGPT)  llama3-med42-8b biomistral-7b biomedgpt-lm-7b openbiollm-llama3-8b
        messages=[{"role": "user", "content": full_prompt}],
        temperature=0,
        top_p=1.0,
        presence_penalty=0,
        frequency_penalty=0,
        max_tokens=2000,
        stream=True
    )
    # return stream.choices[0].message.content.strip()
    return get_from_stream(stream)


# === STEP 3: FORMAT TEXT INTO JSON ===
def format_to_json(text: str) -> str:
    json_prompt = f"""
    You are an assistant that extracts clinical information from text and outputs it as structured JSON.

    The goal is to extract all mentioned symptoms from the provided medical description.
    For each symptom, extract the following fields:
    - "symptom" (the name of the symptom),
    - "onset_day" (day of illness the symptom appears, if mentioned or infer as 0),
    - "duration" (how long it lasts),
    - "severity" (if described, e.g. mild, moderate, severe),
    - "qualitative_values" (any descriptors like 'dry', 'productive', 'intermittent', etc).
    - "type": one of ["main", "associated", "rare"] depending on how characteristic this symptom is for the disease

    Return an array of JSON objects using this schema:

    [
      {{
        "symptom": "<string>",
        "onset_day": "<string>",
        "duration": "<string>",
        "severity": "<string>",
        "qualitative_values": ["<string>"],
        "type": "<string>"
      }}
    ]

    ⚠️ Do NOT use placeholder strings like "string".
    If the value is unknown or not mentioned, return `null` or an empty list ([]).
    Do not truncate the output.
    Generate the full array even if it's long. Don't insert // ...
    Only return valid, parseable JSON.

    Input:
    {text}
    """

    stream = client.chat.completions.create(
        model="llama3-med42-8b",  # вторая модель (например, Nous-Capybara) # nous-capybara-7b-v1
        messages=[{"role": "user", "content": json_prompt}],
        temperature=0,
        max_tokens=5000,
        stream=True
    )
    # return stream.choices[0].message.content.strip()
    return get_from_stream(stream)


def get_from_stream(stream: Stream) -> str:
    # Обработка чанков
    print("\n🧠 Response:")
    raw_content = ""
    for chunk in stream:
        if chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)
            raw_content += chunk.choices[0].delta.content
    return raw_content


# === MAIN PIPELINE ===
def run_pipeline(disease_name: str):
    print(f"query: {disease_name}")
    print("🔎 Генерируем описание от мед LLM...")
    med_text = generate_medical_description(disease_name)
    # custom_print("📋 Текст:", med_text)

    print("\n📦 Форматируем в JSON через Capybara...")
    raw_content = format_to_json(med_text)
    raw_content = clean_json_response(raw_content)
    try:
        parsed = json.loads(raw_content)
        custom_print("\n\n✅ Валидация:", parsed)
    except Exception as e:
        print("\n❌ Validation Error:", e)
        custom_print("🧾 Raw content:", raw_content)


# === Пример вызова ===
if __name__ == "__main__":
    DISEASES = ["Adenovirus infection", "Scarlet fever", "Flu"]
    for disease in DISEASES:
        print(disease.upper(), ":")
        print("="*120)
        run_pipeline(disease)
