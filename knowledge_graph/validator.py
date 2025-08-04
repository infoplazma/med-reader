from transformers import pipeline


MODEL = "facebook/bart-large-mnli"
# Кандидатные метки (можно расширять)
CANDIDATE_TYPES = [
    "Symptom",
    "Test",
    "Pathological_process",
    "Anatomical_structure",
    "Diagnosis",
    "Medication",
    "Procedure",
    "Disease",
    "Treatment",
    "SideEffect",
    "Modifier",
    "Demographic",
    "Other"
]

print(f"Loading '{MODEL}' ")
# Zero-shot классификатор (можно заменить на свою модель)
classifier = pipeline("zero-shot-classification", model=MODEL)
print(f"Loaded")


def suggest_type(entity_text, explanation=None):
    """Предлагает наиболее подходящий тип"""
    prompt = f"{entity_text}. {explanation}" if explanation else entity_text
    result = classifier(prompt, CANDIDATE_TYPES)
    return result["labels"][0], round(result["scores"][0], 3)


def validate_entities(entities: list):
    validated = []
    for ent in entities:
        original_type = ent["type"]
        text = ent["text"]
        explanation = ent.get("dtype_explanation", "")
        suggested_type, confidence = suggest_type(text, explanation)
        is_mismatch = suggested_type.lower() != original_type.lower()

        validated.append({
            "text": text,
            "original_type": original_type,
            "suggested_type": suggested_type,
            "confidence": confidence,
            "match": not is_mismatch,
            "reason": f"Based on the text and explanation, the type '{suggested_type}' has higher semantic relevance."
                      if is_mismatch else "Type matches the context."
        })
    return validated
