import os
import json
from typing import Any, List, Dict
from openai import OpenAI
from dotenv import load_dotenv

# Загружаем переменные из .env
load_dotenv()

API_KEY = os.getenv("API_KEY_OPENAI")
client = OpenAI(api_key=API_KEY)


def analyze_styles_with_openai_json(style_dict, top_n_texts=10, token_limit=3000):
    results = []
    styles = []

    # Сначала формируем serializable список всех стилей
    for (font, size, color), text_freq in style_dict.items():
        sorted_texts = sorted(text_freq.items(), key=lambda x: -x[1])[:top_n_texts]
        trimmed_texts = [{"text": t, "count": c} for t, c in sorted_texts]
        styles.append({
            "style": [font, size, color],
            "examples": trimmed_texts
        })

    current_chunk = []
    current_tokens = 0

    print("Analyzing...")
    for style_data in styles:
        est_tokens = estimate_tokens_per_style(style_data)

        # Если добавление этого стиля превысит лимит — отправляем текущий чанк
        if current_tokens + est_tokens > token_limit and current_chunk:
            results += send_chunk_to_openai(current_chunk)
            current_chunk = []
            current_tokens = 0

        current_chunk.append(style_data)
        current_tokens += est_tokens

    # Отправить последний чанк, если остался
    if current_chunk:
        results += send_chunk_to_openai(current_chunk)

    return results


def estimate_tokens_per_style(style_data: dict) -> int:
    """Грубая оценка количества токенов на стиль."""
    # Примерная формула: стиль + ~30 токенов на каждый пример
    num_texts = len(style_data["examples"])
    return 20 + num_texts * 30


def send_chunk_to_openai(chunk):
    prompt = f"""
You are analyzing a set of text styles extracted from a PDF.
Each style includes:
- font
- size
- color
- list of most frequent lines of text (with counts)

Your task is:
1. Identify which styles are most likely used for **headings** (section titles, subsection headers).
2. For each such style, return:
   - the style info (font, size, color)
   - a list of the most common texts (with counts)

Prioritize styles where:
- text appears repeatedly across pages
- text is short, informative, and consistent
- style is visually distinct from the body text

Ignore:
- styles used once
- styles with repeated symbols, page numbers, figure captions, etc.

Return ONLY valid JSON like this:
[
  {{
    "style": ["Calibri-Bold", 9.96, "#000000"],
    "headings": [
      {{"text": "What are the symptoms?", "count": 36}},
      {{"text": "How is it spread?", "count": 36}}
    ]
  }}
]

Here is the input data:
{json.dumps(chunk, indent=2, ensure_ascii=False)}
""".strip()

    print(f"Analyzing chunk with ~{len(chunk)} styles...")
    try:
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        print("⚠️ Ошибка парсинга JSON:", e)
        print(f"\n{chunk=}\n")
        print(response.choices[0].message.content)
        return []


def extract_features(heading_styles: List) -> List[Dict[str, Any]]:
    """

    :param heading_styles:
    :return:
    """
    return [dict(zip(["font", "size", "color"], hf['style'])) for hf in heading_styles]


if __name__ == "__main__":
    import os
    from core.utils import custom_print, save_json, create_local_logger
    from block_parser.block_fun.pdf_span_parser import get_all_spans
    from block_parser.block_fun.headers_extractor import (get_main_text_properties,
                                                          extract_headers_from_spans,
                                                          trim_style_dict)

    DIR = "../../data/books/en_ext"
    PDF_FILE = "Easy Paediatrics.pdf"
    PDF_FILE = "Guide-to-Common-Childhood-Infections-2023_Final-Approved.pdf"
    # PDF_FILE = "Manual_of_childhood_infections.pdf"

    DATA_TEST_DIR = "../../tests/data/headings"
    heading_features_json_file = os.path.join(DATA_TEST_DIR, PDF_FILE.replace(".pdf", "_heading_features.json"))

    pdf_path = os.path.join(DIR, PDF_FILE)
    # pages = list(range(1, 20))  # актуальный диапазон

    print(f"{PDF_FILE}\n")
    print("=" * 180)
    print("Getting spans...")
    spans = get_all_spans(pdf_path)
    # Вывод первых 5 спанов для проверки
    for span in spans[:5]:
        print(span)
    main_text_props = get_main_text_properties(spans)
    print(f"\n{main_text_props = }\n")

    raw_styles = extract_headers_from_spans(spans, main_text_props)
    custom_print("raw_styles:", raw_styles, width=180)

    # Обрезаем стили по частоте и длине
    trimmed_styles = trim_style_dict(raw_styles, min_items=1, top_k=10,main_text_props=main_text_props)
    custom_print("trimmed_styles:", trimmed_styles, width=180)

    # Анализируем стили
    heading_features = analyze_styles_with_openai_json(trimmed_styles, top_n_texts=10, token_limit=3000)

    print("=" * 180)
    print("Detected heading styles:")
    for h in heading_features:
        print(h)

    logger = create_local_logger()
    save_json(heading_features, heading_features_json_file, logger)
