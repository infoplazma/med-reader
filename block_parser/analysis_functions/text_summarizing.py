import re
from llama_cpp import Llama


def summarize_text(text: str, llm: Llama, max_prompt_tokens: int = 7000, max_response_tokens: int = 512) -> str:
    """
    Формирует краткое медицинское резюме текста страницы.
    """
    # Очистка и укоротить при необходимости
    cleaned_text = re.sub(r"[^\x20-\x7E\n]", " ", text)  # удаление нестандартных символов
    cleaned_text = re.sub(r"\s+", " ", cleaned_text).strip()

    # Ограничим текст по длине (чтобы весь prompt + output < n_ctx)
    approx_prompt = cleaned_text[:max_prompt_tokens]

    prompt = f"""
You are a medical expert assistant.

Summarize the following clinical textbook text into a short, coherent paragraph that highlights the key medical 
conditions, pathogens, symptoms, and treatments discussed. Do not include headings or irrelevant text.

TEXT:
{approx_prompt}

SUMMARY:
""".strip()

    try:
        llm.reset()
        response = llm(prompt=prompt, max_tokens=max_response_tokens)
        result_text = response["choices"][0]["text"].strip()
        return result_text
    except Exception as e:
        return f"Error during summarization: {str(e)}"
