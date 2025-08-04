import json
from ollama import Client, GenerateResponse
import networkx as nx
import matplotlib.pyplot as plt
from core.utils import custom_print, clean_json_response

MODEL_NAME = "med42-gguf"
# Стандартизированные отношения
RELATION_MAP = {
    "treats": "requires",  # нормализуем
    "treat": "requires",
    "manages": "requires",
    "is treated with": "requires",
    # Допустимые уже: confirms, causes, may_cause, leads_to
}

# Инициализация клиента
client = Client(host='http://localhost:11434')  # убедись, что Ollama запущен


# Функция генерации
def extract_entities_relations(text: str, model: str = MODEL_NAME) -> dict:
    prompt = f"""
You are a medical NLP assistant. Given the following clinical text, extract medical entities and classify each as one of:
Disease, Symptom, Test, Diagnosis, Treatment, SideEffect.
Then extract relationships between them, using relation types like:
causes, leads_to, confirms, requires, may_cause.

Return response in JSON format with:
{{
  "entities": [{{"text": "...", "type": "..."}}],
  "relations": [{{"source": "...", "relation": "...", "target": "..."}}]
}}

Text:
\"\"\"
{text}
\"\"\"
"""
    response: GenerateResponse = client.generate(model=model,
                                                 prompt=prompt,
                                                 options={
                                                     "temperature": 0.0,
                                                     "num_predict": 10000,
                                                 })
    raw_content = response['response']
    cleaned_content = clean_json_response(raw_content)
    # Попытка вычленить JSON из ответа
    try:
        parsed = json.loads(cleaned_content)
        return parsed
    except Exception as e:
        print("❌ Failed to parse response:", e)
        return {"entities": [], "relations": []}


# Функции построения графа
def build_graph(entities, relations):
    G = nx.DiGraph()
    for ent in entities:
        G.add_node(ent["text"], label=ent["type"])
    for rel in relations:
        G.add_edge(rel["source"], rel["target"], relation=rel["relation"])
    return G


def visualize_graph(G, title="Medical Knowledge Graph"):
    pos = nx.spring_layout(G, seed=42)
    node_labels = {n: f"{n}\n({G.nodes[n]['label']})" for n in G.nodes}
    edge_labels = nx.get_edge_attributes(G, 'relation')

    plt.figure(figsize=(14, 9))
    nx.draw(G, pos, with_labels=True, labels=node_labels,
            node_size=2500, node_color='lightgreen', font_size=9)
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_color='darkred')
    plt.title(title, fontsize=14)
    plt.axis('off')
    plt.show()


# Правила для авто-дополнения связей
def auto_extend_relations(entities, relations):
    existing = {(rel["source"], rel["relation"], rel["target"]) for rel in relations}
    types = {ent["text"]: ent["type"] for ent in entities}
    new_relations = []

    for source in entities:
        for target in entities:
            if source == target:
                continue
            s_text, s_type = source["text"], source["type"]
            t_text, t_type = target["text"], target["type"]

            # Пропущенная симптоматика
            if s_type == "Disease" and t_type == "Symptom":
                candidate = (s_text, "causes", t_text)
            elif s_type == "Symptom" and t_type == "Test":
                candidate = (s_text, "leads_to", t_text)
            elif s_type == "Disease" and t_type == "Test":
                candidate = (s_text, "requires", t_text)
            elif s_type == "Symptom" and t_type == "Disease":
                candidate = (t_text, "causes", s_text)
            else:
                continue

            if candidate not in existing:
                new_relations.append({
                    "source": candidate[0],
                    "relation": candidate[1],
                    "target": candidate[2]
                })

    return relations + new_relations


# Применим стандартизацию
def standardize_relations(relations):
    for rel in relations:
        original = rel["relation"]
        rel["relation"] = RELATION_MAP.get(original.lower(), original)
    return relations


def remove_duplicate_relations(relations):
    seen = set()
    unique = []
    for rel in relations:
        key = (rel["source"], rel["relation"], rel["target"])
        if key not in seen:
            seen.add(key)
            unique.append(rel)
    return unique


if __name__ == "__main__":
    # === Пример текста ===
    text = """
    The patient was diagnosed with hypertension and reported frequent headaches. 
    A blood pressure test was conducted, which confirmed elevated systolic levels. 
    To manage the condition, the patient was prescribed beta-blockers. 
    However, the treatment caused dizziness and occasional fatigue.
    """

    # Выполнение
    parsed_data = extract_entities_relations(text)
    custom_print("parsed_data:", parsed_data)
    # === ДОПОЛНИТЕЛЬНЫЙ ШАГ перед построением графа ===
    parsed_data["relations"] = standardize_relations(parsed_data["relations"])
    parsed_data["relations"] = auto_extend_relations(parsed_data["entities"], parsed_data["relations"])
    parsed_data["relations"] = remove_duplicate_relations(parsed_data["relations"])
    custom_print("Обновленные связи:", parsed_data["relations"])
    G = build_graph(parsed_data["entities"], parsed_data["relations"])
    visualize_graph(G)
