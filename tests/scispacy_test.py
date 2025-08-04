import spacy
from scispacy.linking import EntityLinker

# Загрузка модели
nlp = spacy.load("en_core_sci_sm")

# Добавление компонента EntityLinker
nlp.add_pipe("scispacy_linker", config={"resolve_abbreviations": True, "linker_name": "umls"})

# Пример текста
text = """
Respiratory distress is defi ned as increased work of breathing that causes 
a sense of altered well-being. The hallmarks are use of accessory muscles 
and tachypnoea. Distress can be caused by disorders of gas exchange (O2
absorption, or CO2 elimination), respiratory drive, neuromuscular disease, 
and infection (see Box 5.1).
"""

doc = nlp(text)

# Получение компонента linker
linker = nlp.get_pipe("scispacy_linker")

# Обработка сущностей
for ent in doc.ents:
    print(f"Entity: {ent.text}")
    for umls_ent in ent._.kb_ents[:3]:  # Топ-3 совпадения
        cui = umls_ent[0]
        score = umls_ent[1]
        name = linker.kb.cui_to_entity[cui].canonical_name
        print(f"  🔗 CUI: {cui}, Name: {name}, Score: {score:.4f}")
