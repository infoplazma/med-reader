import re

# Регулярка: начинается с заглавной буквы, далее буквы/пробелы/цифры, нет точки на конце
PATTERN = r'^[А-ЯA-Z][\w\s\-,:;()]*[^\.]$'


def is_heading_re(text: str) -> bool:
    return re.match(PATTERN, text) is not None


def is_heading_grok(text: str) -> bool:
    """
    Determines if the given text is likely a heading based on common characteristics.

    Args:
        text (str): The text to analyze.

    Returns:
        bool: True if the text is likely a heading, False otherwise.
    """
    # Remove leading/trailing whitespace
    text = text.strip()

    # Empty or very short text is unlikely a heading
    if not text or len(text) < 3:
        return False

    # Check length: headings are typically under 100 chars or 12 words
    word_count = len(text.split())
    if word_count > 12 or len(text) > 100:
        return False

    # Check for sentence-ending punctuation (headings rarely end with . or ?)
    if text.endswith(('.', '?', '!')):
        return False

    # Check for title case or significant capitalization
    words = text.split()
    capitalized_count = sum(1 for word in words if word and word[0].isupper())
    # At least half of the words should be capitalized, or the first word
    if capitalized_count < max(1, len(words) // 2) and not words[0][0].isupper():
        return False

    # Avoid texts that look like full sentences (e.g., containing verbs or conjunctions)
    # [' is ', ' are ', ' was ', ' were ', ' and ', ' but ', ' or ']
    sentence_indicators = [' is ', ' are ', ' was ', ' were ', ' but ', ' or ']
    if any(indicator in text.lower() for indicator in sentence_indicators):
        return False

    # If all checks pass, it's likely a heading
    return True


def is_heading_openai(text: str) -> bool:
    text = text.strip()

    # Признак 1: Короткая строка (не более 10 слов)
    if len(text.split()) > 10:
        return False

    # Признак 2: Начинается с большой буквы или состоит полностью из заглавных
    if not (text and (text[0].isupper() or text.isupper())):
        return False

    # Признак 3: Не заканчивается точкой (или другим завершительным знаком)
    if text[-1] in ".!?":
        return False

    # Признак 4: Минимум пунктуации (разрешаем только некоторые знаки внутри)
    if re.search(r'[;:]', text):
        return False

    # Признак 5: Нет цифр в начале (не относится к "1. Введение" — обычно это подзаголовки)
    if re.match(r"^\d", text):
        return False

    # Признак 6: Markdown- или HTML-заголовок
    if re.match(r'^(#{1,6}\s+.+)$', text):  # Markdown
        return True
    if re.match(r'^<h[1-6]>.*</h[1-6]>$', text, re.IGNORECASE):  # HTML
        return True

    return True


if __name__ == "__main__":
    # Примеры использования
    texts = [
        "Это Заголовок",
        "Пример заголовка",
        "ЗАГОЛОВОК",
        "Не заголовок.",
        "тоже не заголовок",
        "123",
        "*Indicates a reportable disease",
        "Campylobacter*",
        "Chickenpox (Varicella)*",
        "Common Cold/Croup",
        "•",
        "ab",
        "Ab"
    ]

    print("\n")
    for text in texts:
        re_res = f"Re:'{text}' - " + (f"заголовок" if is_heading_re(text) else f"не заголовок")
        is_hed_res = " Is_head - " + (f"заголовок" if is_heading_grok(text) else f"не заголовок")
        print(re_res, is_hed_res)

