import json
from typing import Any, Literal
from ollama import Client, GenerateResponse
import networkx as nx
import matplotlib.pyplot as plt
from core.utils import custom_print, clean_json_response
from validator import validate_entities

MODEL_NAME = "med42-gguf"

#  Кандидатные классы
ENTITY_LABELS = [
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

RELATION_MAP = {
    "treats": "requires",
    "treat": "requires",
    "manages": "requires",
    "is treated with": "requires",
}

# Шаблоны правил: (source_type, relation, target_type)
RULES = [
    ("Disease", "causes", "Symptom"),
    ("Symptom", "leads_to", "Test"),
    ("Test", "confirms", "Disease"),
    ("Disease", "requires", "Test"),
    ("Treatment", "requires", "Test"),
    ("Treatment", "requires", "Diagnosis"),
    ("Diagnosis", "confirms", "Disease"),
    ("Symptom", "suggests", "Disease"),
    ("Symptom", "caused_by", "Disease"),
]


class MedicalGraphBuilder:
    def __init__(self, model_name=MODEL_NAME):
        self.client = Client(host='http://localhost:11434')
        self.model_name = model_name
        self.entities = None
        self.relations = None
        self.rules = None

    def get_json_response(self, prompt: str, error_msg: str, error_return: Any = None) -> Any:
        response = self.client.generate(
            model=self.model_name,
            prompt=prompt,
            options={"temperature": 0.0}
        )
        raw_content = clean_json_response(response['response'])
        try:
            return json.loads(raw_content)
        except Exception as e:
            print(error_msg, e)
            print(raw_content)
            return error_return

    def extract_entity_texts(self, text: str) -> list:
        prompt = f"""
        Extract a list of distinct medical entities from the text.
        Return only a JSON array of strings like ["entity1", "entity2", ...].
    
        Text:
        \"\"\"{text}\"\"\"
        """
        return self.get_json_response(prompt, "❌ Failed to parse entity texts:", [])

    def classify_entity_types(self, entity_list: list) -> list:
        # Given the following medical text and a list of detected entity mentions, classify each into one of:
        prompt = f"""
        Given the following a list of detected medical entity mentions, classify each into one of:
        {", ".join(ENTITY_LABELS)}
    
        For each entity, also explain briefly why that type was chosen.
    
        Return a JSON list like:
        [
          {{
            "text": "...",
            "type": "...",
            "dtype_explanation": "Reason..."
          }}
        ]
    
        Entities:
        {json.dumps(entity_list)}
        
        Output only JSON, no extra text
        """
        return self.get_json_response(prompt, "❌ Failed to parse entity types:", [])

    def extract_entity_dtype(self, entity: dict) -> dict:
        prompt = f"""
        Given the following medical entity mention "{entity['text']}" of type "{entity['type']}".
        Determine how this entity is measured, in numerical or categorical terms. If numeric, give in what 
        unit is it measured. If categorical, then unit is "string"
        
        Return a JSON like:
        {{"type": "...", "unit": "..."}}
        
        Output only JSON, no extra text
        """
        return self.get_json_response(prompt, "❌ Failed to parse entity dtypes:", {})

    def extract_entity_values(self, entity: dict, text: str, dtype: dict) -> dict:
        numeric_prompt = """
        Given the following medical text and the entity mention "{entity_text}" of type "{entity_type}", 
        extract from text the numerical value range of change of min. and max. The range of numerical values of 
        the "{entity_text}" presented in units of measurement indicated in the text.
        If nothing was extracted, return the empty list.
        
        Also include a short "values_explanation": a one-sentence justification for the extracted values.
    
        Return JSON like:
        {{
          "values": [min, max],
          "unit": "...",
          "values_explanation": "..."
        }}
    
        Text:
        \"\"\"{text}\"\"\"
        
        Output only JSON, no extra message
        """
        categorical_prompt = """
        Given the following medical text and the entity mention "{entity_text}" of type "{entity_type}", 
        extract from the text all possible categorical meanings, characteristics, possible degrees of severity and any 
        entities related to the features of the "{entity_text}". And return everything extracted as a list of values,
        if nothing was extracted, return the empty list. 

        Also include a short "values_explanation": a one-sentence justification for the extracted values.

        Return JSON like:
        {{
          "values": ["...", "..."],
          "values_explanation": "..."
        }}

        Text:
        \"\"\"{text}\"\"\"

        Output only JSON, no extra message
        """

        if dtype['type'] == 'numeric':
            prompt = numeric_prompt.format(entity_text=entity["text"], entity_type=entity["type"], text=text)
        else:
            prompt = categorical_prompt.format(entity_text=entity["text"], entity_type=entity["type"], text=text)

        response = self.client.generate(
            model=self.model_name,
            prompt=prompt,
            options={"temperature": 0.0}
        )
        raw_content = clean_json_response(response['response']).replace(")", "]")
        try:
            parsed = json.loads(raw_content)
            # Добавим dtype по структуре (автоматически определим)
            if dtype['type'] != 'numeric':
                parsed["unit"] = "string"
            return parsed
        except Exception as e:
            print(f"⚠️ Fallback for '{entity['text']}' due to error:", e)
            print(f"raw_content:\n{raw_content}")
            return {
                "values": [],
                "unit": "string",
                "values_explanation": "Fallback due to parsing error."
            }

    def extract_symptom_features(self, symptom_name: str, text: str):
        prompt = f"""
        Extract all clinically relevant attributes of the given symptom from the clinical text below.

        Return the result as a JSON object with the following fields:
        
        - "symptom": string  
        - "location": string or null  
        - "duration": string or null  
        - "severity": string or null  
        - "frequency": string or null  
        - "onset": string or null  
        - "quality": list of strings (e.g., "sharp", "burning")  
        - "clinical_features": list of strings (specific types or descriptors of the symptom — e.g., "dry", "productive", "aphonia", "vesicular", "mottled")  
        - "progression": list of strings
        - "radiation": list of strings  
        - "associated_conditions": list of strings  
        - "triggering_factors": list of strings  
        - "relieving_factors": list of strings  
        - "aggravating_factors": list of strings  
        - "modifying_factors": list of strings  
        - "impact_on_daily_life": string or null  
        - "previous_episodes": string or null  
        - "numeric_values": dictionary with key-value pairs (e.g., "temperature": [min, max]) if measurable
        
        Use `null` for missing string fields, empty `[]` for missing lists, and omit `numeric_values` if not applicable.
        
        Symptom: "{symptom_name}"
        
        Text:
        \"\"\"{text}\"\"\"
        
        Output only JSON, no extra text:
        """
        return self.get_json_response(prompt, "❌ Failed to parse symptom features:", {})

    def extract_relations(self, text: str, entity_names: list) -> list:
        prompt = f"""
        You are a relation extraction model. Given a list of medical entities and a clinical text,
        extract relationships using one of: causes, leads_to, confirms, requires, may_cause.
        
        Return JSON with "relations": [{{"source": ..., "relation": ..., "target": ...}}]
        
        Entities: {entity_names}
        
        Text:
        \"\"\"
        {text}
        \"\"\"
        
        Output only JSON, no extra text
        """
        response: GenerateResponse = self.client.generate(
            model=self.model_name,
            prompt=prompt,
            options={"temperature": 0.0, "num_predict": 10000}
        )
        raw = clean_json_response(response['response'])
        try:
            return json.loads(raw).get("relations", [])
        except Exception as e:
            print("❌ Failed to parse relations:", e)
            return []

    @staticmethod
    def flatten_relations(relations: list) -> list:
        """Разворачивает связи, где source или target — список."""
        flattened = []
        for rel in relations:
            sources = rel["source"] if isinstance(rel["source"], list) else [rel["source"]]
            targets = rel["target"] if isinstance(rel["target"], list) else [rel["target"]]
            for s in sources:
                for t in targets:
                    flattened.append({
                        "source": s,
                        "relation": rel["relation"],
                        "target": t
                    })
        return flattened

    @staticmethod
    def standardize_relations(relations):
        for rel in relations:
            original = rel["relation"]
            rel["relation"] = RELATION_MAP.get(original.lower(), original)
        return relations

    @staticmethod
    def auto_extend_relations(entities, relations):
        """
        Добавляет логически обоснованные связи между сущностями, если они отсутствуют.
        """
        existing = {(r["source"], r["relation"], r["target"]) for r in relations}
        new_relations = []

        types = {e["text"]: e["type"] for e in entities}

        for source in entities:
            for target in entities:
                if source["text"] == target["text"]:
                    continue

                s_text, s_type = source["text"], source["type"]
                t_text, t_type = target["text"], target["type"]

                for rule in RULES:
                    if (s_type, rule[1], t_type) == rule:
                        candidate = (s_text, rule[1], t_text)
                        if candidate not in existing:
                            new_relations.append({
                                "source": s_text,
                                "relation": rule[1],
                                "target": t_text
                            })

        return relations + new_relations

    @staticmethod
    def remove_duplicate_relations(relations):
        seen = set()
        unique = []
        for rel in relations:
            key = (rel["source"], rel["relation"], rel["target"])
            if key not in seen:
                seen.add(key)
                unique.append(rel)
        return unique

    def process_text(self, text):
        # 1. Извлечение только текстов сущностей
        entity_names = self.extract_entity_texts(text)
        if not entity_names:
            print("⚠️ No entity names extracted.")
            return None

        custom_print("entity_names:", entity_names)

        # 2. Классификация сущностей по типам с объяснением
        self.entities = self.classify_entity_types(entity_names)
        if not self.entities:
            print("⚠️ Entity types not classified.")
            return None

        custom_print("entities:", self.entities)

        print("Validation...")
        validated = validate_entities(self.entities)
        custom_print("validated entities:", validated)

        # 3. Извлечение значений (range/categories) и объяснений
        for ent in self.entities:
            if ent["type"] in ["Symptom", "Test"]:
                dtype = self.extract_entity_dtype(ent)
                print(f"{ent} -> {dtype}")
                if ent["type"] == "Symptom":
                    symptom_features = self.extract_symptom_features(ent['text'], text)
                    custom_print(f"\"{ent['text']}\" features:", symptom_features)
                # values = self.extract_entity_values(ent, text, dtype)
                # print(f"{ent['text']} -> {values}")
        #         value_info = self.extract_entity_values(ent, text)
        #
        #         ent["values"] = {
        #             "dtype": value_info.get("dtype", "categorical"),
        #             "categories": value_info.get("categories", []),
        #             "range": value_info.get("range", [])
        #         }
        #
        #         ent["dtype_explanation"] = ent.get("dtype_explanation", "")
        #         ent["values_explanation"] = value_info.get("values_explanation", "")
        #
        # # 4. Лог сущностей
        # custom_print("Extracted Entities:", self.entities)
        #
        # # 5. Извлечение связей
        # self.relations = self.extract_relations(text, [e["text"] for e in self.entities])
        # custom_print("Extracted Relations:", self.relations)
        #
        # # 6. Обработка и нормализация связей
        # self.relations = self.flatten_relations(self.relations)
        # self.relations = self.standardize_relations(self.relations)
        # self.relations = self.auto_extend_relations(self.entities, self.relations)
        # self.relations = self.remove_duplicate_relations(self.relations)
        # return self.entities, self.relations

    def make_rules(self, id_source: str = "Unknown") -> dict:
        """
        Генерирует диагностические правила из симптомов и тестов,
        связываемых с диагнозами или заболеваниями.
        """
        rules = []
        diseases = [e for e in self.entities if e["type"] == "Disease"]

        for disease in diseases:
            condition_list = []
            disease_name = disease["text"]

            seen_conditions = set()

            for rel in self.relations:
                if rel["target"] == disease_name:
                    source_entity = next((e for e in self.entities if e["text"] == rel["source"]), None)
                    if not source_entity:
                        continue

                    if source_entity["type"] in ["Symptom", "Test"]:
                        entry = {"type": source_entity["type"].lower(), "name": source_entity["text"]}

                        values = source_entity.get("values", {})
                        if values.get("dtype") == "categorical":
                            entry["values"] = values.get("categories", [])
                        elif values.get("dtype") == "numerical":
                            entry["range"] = values.get("range", [])

                        key = (entry["type"], entry["name"])
                        if key not in seen_conditions:
                            seen_conditions.add(key)
                            condition_list.append(entry)

            if condition_list:
                rules.append({
                    "disease": disease_name,
                    "conditions": condition_list
                })

        self.rules = {"id_source": id_source, "rules": rules}
        return self.rules

    def build_graph(self):
        graph = nx.DiGraph()

        # Добавляем узлы из self.entities
        for ent in self.entities:
            values = ent.get("values", {})
            graph.add_node(
                ent["text"],
                label=ent.get("type", "Unknown"),
                dtype=values.get("dtype", ""),
                categories=values.get("categories", []),
                range=values.get("range", []),
                dtype_explanation=ent.get("dtype_explanation", ""),
                values_explanation=ent.get("values_explanation", "")
            )

        # Добавляем ребра и убеждаемся, что все узлы существуют
        for rel in self.relations:
            src = rel["source"]
            tgt = rel["target"]
            graph.add_edge(src, tgt, relation=rel["relation"])

            # 🧩 Добавляем недостающие узлы, если их нет в entities
            for node in [src, tgt]:
                if node not in graph.nodes:
                    print(f"⚠️ Node '{node}' found in relations but not in entities. Adding as Unknown.")
                    graph.add_node(
                        node,
                        label="Unknown",
                        dtype="",
                        categories=[],
                        range=[],
                        dtype_explanation="Not defined in entities",
                        values_explanation="Not defined in entities"
                    )

        return graph

    @staticmethod
    def visualize_simple_graph(graph, title="Medical Knowledge Graph"):
        pos = nx.spring_layout(graph, seed=42)

        node_labels = {
            n: f"{n}\n({graph.nodes[n].get('label', 'Unknown')})"
            for n in graph.nodes
        }

        edge_labels = nx.get_edge_attributes(graph, 'relation')

        plt.figure(figsize=(14, 9))
        nx.draw(graph, pos, with_labels=True, labels=node_labels,
                node_size=2500, node_color='lightgreen', font_size=9)
        nx.draw_networkx_edge_labels(graph, pos, edge_labels=edge_labels, font_color='darkred')
        plt.title(title, fontsize=14)
        plt.axis('off')
        plt.show()

    @staticmethod
    def visualize_full_graph(graph, title="Medical Knowledge Graph"):
        pos = nx.spring_layout(graph, seed=42)
        node_labels = {}

        for n in graph.nodes:
            node_data = graph.nodes[n]
            label_parts = [f"{n}"]
            label_parts.append(f"({node_data.get('label', '')})")

            # Добавим значения
            dtype = node_data.get("dtype", "")
            if dtype == "categorical":
                cats = node_data.get("categories", [])
                if cats:
                    label_parts.append(f"[{', '.join(cats)}]")
            elif dtype == "numerical":
                rng = node_data.get("range", [])
                if rng and len(rng) == 2:
                    label_parts.append(f"[{rng[0]}–{rng[1]})")

            # Добавим пояснения, если есть
            if "dtype_explanation" in node_data:
                label_parts.append(f"\n⇨ {node_data['dtype_explanation']}")
            if "values_explanation" in node_data:
                label_parts.append(f"\n⇒ {node_data['values_explanation']}")

            # Финальная подпись
            node_labels[n] = '\n'.join(label_parts)

        edge_labels = nx.get_edge_attributes(graph, 'relation')

        plt.figure(figsize=(16, 10))
        nx.draw(graph, pos, with_labels=True, labels=node_labels,
                node_size=3000, node_color='lightblue', font_size=8, font_weight='bold')
        nx.draw_networkx_edge_labels(graph, pos, edge_labels=edge_labels, font_color='darkred')
        plt.title(title, fontsize=16)
        plt.axis('off')
        plt.tight_layout()
        plt.show()

    def render_graph(self, vis: Literal['simple', 'full'] = None):
        # 7. Построение и визуализация графа
        graph = self.build_graph()
        if graph.number_of_nodes() == 0:
            print("⚠️ Graph is empty, nothing to visualize.")
            return None
        if vis == 'full':
            self.visualize_full_graph(graph)
        else:
            self.visualize_simple_graph(graph)
        return graph

    @staticmethod
    def visualize_rules_tree(rules: dict, title: str = "Diagnostic Rule Tree"):
        graph = nx.DiGraph()
        id_source = rules.get("id_source", "unknown")
        rule_set = rules.get("rules", [])

        for rule in rule_set:
            disease = rule["disease"]
            disease_node = f"Disease: {disease}"
            graph.add_node(disease_node)

            for cond in rule["conditions"]:
                label = f"{cond['type'].capitalize()}: {cond['name']}"
                if "values" in cond and cond["values"]:
                    label += f"\n[{', '.join(cond['values'])}]"
                elif "range" in cond and cond["range"]:
                    label += f"\n[{cond['range'][0]}–{cond['range'][1]})"

                graph.add_node(label)
                graph.add_edge(label, disease_node)

        # Отображение
        pos = nx.spring_layout(graph, seed=42)
        plt.figure(figsize=(14, 10))
        nx.draw(graph, pos, with_labels=True, node_size=3000, node_color='lightcoral', font_size=9, font_weight='bold')
        plt.title(title + f" (Source: {id_source})", fontsize=14)
        plt.axis('off')
        # plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    # === Пример текста ===
    TEXT = """
    The typical symptoms of airways involvement include fever, pharyngitis, sore throat and cough. In the case of lower 
    respiratory tract infections (LRTIs), i.e., pneumonia and bronchiolitis, children usually have prodromes such as 
    fever and myalgia with worsening cough and dyspnea, and they are unresponsive to antibiotic therapy [8,10,23,24]. 
    Severe respiratory infections, requiring intensive care unit admission or invasive or non-invasive ventilation, 
    are more apparent with HAdV type 7 and 8 and affect up to 15–20% of children with adenoviral LRTIs, mainly young 
    infants and those with underlying conditions [12,24]. Up to 5–9% of severe adenoviral LRTIs have been reported to 
    result in death [24,25]. In the case of pneumonia, the clinical presentation of HAdV is basically similar to that 
    of bacterial infections (high-grade fever, poor general conditions, possible tachypnea or dyspnea, 
    crackles on auscultation) and further investigation is required to ascertain the etiology, as discussed in the 
    following paragraphs.
    """
    # TEXT = """
    # Due to the fact that it is capable of entering into different types of cells, HAdV has been found in lung cells,
    # epithelial cells, in brain tissue, in intestinal lymphocytes and in T lymphocytes of tonsils and adenoids.
    # HAdV can be internalized in cells without active replication, even in the absence of acute disease.
    # The gastrointestinal tract represents the most important site of persistence in children.
    # Infected mucosal lymphocytes in which HAdV persists in a subclinical state have been shown to be the
    # source for viral reactivation during periods of severe immunosuppression, such as for stem cell transplantation
    # [9,16]. The virus has shown the ability to replicate in epithelial gastrointestinal cells, suggesting that
    # mucosal lymphocytes account for a reservoir of HAdV. As a consequence, in these patients, the rise of the number
    # of copies in stools predicts the risk of HAdV viremia and disseminated infection
    # """

    # Выполнение
    g_builder = MedicalGraphBuilder()
    g_builder.process_text(TEXT)
    # g_builder.render_graph()
    # rules = g_builder.make_rules(id_source="example_001")
    # print(json.dumps(rules, indent=2))
    # g_builder.visualize_rules_tree(rules)
