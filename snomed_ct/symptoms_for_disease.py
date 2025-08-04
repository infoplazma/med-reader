import pandas as pd
import sqlite3
import os
import pickle
from collections import deque
import re
import json

# Пути к файлам
DIR = r"D:\med_db\SnomedCT_InternationalEdition_PRODUCTION_20250401T120000Z\Snapshot\Terminology"
CONCEPTS_FILE = os.path.join(DIR, 'sct2_Concept_Snapshot_International_20250401.txt')
DESCRIPTIONS_FILE = os.path.join(DIR, 'sct2_Description_Snapshot-en_International_20250401.txt')
RELATIONSHIPS_FILE = os.path.join(DIR, 'sct2_Relationship_Snapshot_International_20250401.txt')
OWL_FILE = os.path.join(DIR, 'sct2_sRefset_OWLExpressionSnapshot_International_20250401.txt')
DB_FILE = "snomed_relations_international.db"
RELATION_TYPES_CACHE = "relation_types_cache_international.pkl"
SYMPTOM_CACHE = "symptom_descendants.pkl"
FEVER_CACHE = "fever_descendants.pkl"
INFLUENZA_CACHE = "influenza_descendants.pkl"
MEASLES_CACHE = "measles_descendants.pkl"


def setup_database():
    """Настраивает SQLite базу с отношениями."""
    db_exists = os.path.exists(DB_FILE)
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()

    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='relationships'")
    table_exists = cursor.fetchone() is not None

    if not db_exists or not table_exists:
        print("Создание таблицы relationships...")
        relationships_df = pd.read_csv(RELATIONSHIPS_FILE, sep='\t', dtype=str)
        relationships_df.to_sql('relationships', conn, if_exists='replace', index=False)

    cursor.execute("SELECT name FROM sqlite_master WHERE type='index'")
    existing_indexes = {row[0] for row in cursor.fetchall()}

    required_indexes = {
        'idx_sourceId': 'CREATE INDEX IF NOT EXISTS idx_sourceId ON relationships(sourceId)',
        'idx_destinationId': 'CREATE INDEX IF NOT EXISTS idx_destinationId ON relationships(destinationId)',
        'idx_typeId': 'CREATE INDEX IF NOT EXISTS idx_typeId ON relationships(typeId)'
    }

    for idx_name, idx_query in required_indexes.items():
        if idx_name not in existing_indexes:
            print(f"Создание индекса {idx_name}...")
            cursor.execute(idx_query)

    conn.commit()
    return conn


def load_relation_type_terms():
    """Загружает или кэширует термины для типов отношений."""
    if os.path.exists(RELATION_TYPES_CACHE):
        with open(RELATION_TYPES_CACHE, 'rb') as f:
            return pickle.load(f)

    print("Загрузка описаний для типов отношений...")
    relationships_df = pd.read_csv(RELATIONSHIPS_FILE, sep='\t', dtype=str)
    type_ids = relationships_df['typeId'].unique()

    descriptions_df = pd.read_csv(DESCRIPTIONS_FILE, sep='\t', dtype=str)
    relation_types = descriptions_df[
        (descriptions_df['active'] == '1') &
        (descriptions_df['typeId'] == '900000000000003001') &  # FSN
        (descriptions_df['conceptId'].isin(type_ids))
        ][['conceptId', 'term']].drop_duplicates(subset=['conceptId'])

    relation_types_dict = dict(zip(relation_types['conceptId'], relation_types['term']))

    with open(RELATION_TYPES_CACHE, 'wb') as f:
        pickle.dump(relation_types_dict, f)

    return relation_types_dict


def compute_descendants_iterative(root_id, parent_to_children):
    """Итеративный поиск потомков концепта."""
    print(f"Поиск потомков для {root_id}...")
    descendants = set()
    queue = deque([root_id])
    while queue:
        parent_id = queue.popleft()
        children = parent_to_children.get(parent_id, [])
        descendants.update(children)
        queue.extend(children)
    print(f"Найдено потомков: {len(descendants)}")
    return descendants


def load_or_compute_descendants(root_id, cache_file):
    """Загружает или вычисляет потомков концепта."""
    if os.path.exists(cache_file):
        with open(cache_file, 'rb') as f:
            descendants = pickle.load(f)
            print(f"Загружено потомков из кэша ({cache_file}): {len(descendants)}")
            return descendants

    print("Загрузка relationships...")
    relationships_df = pd.read_csv(RELATIONSHIPS_FILE, sep='\t', dtype=str)
    is_a_df = relationships_df[
        (relationships_df['active'] == '1') &
        (relationships_df['typeId'] == '116680003')  # IS_A
        ]

    print("Создание словаря parent_id -> children_ids...")
    parent_to_children = {}
    for _, row in is_a_df.iterrows():
        parent_id = row['destinationId']
        child_id = row['sourceId']
        if parent_id not in parent_to_children:
            parent_to_children[parent_id] = []
        parent_to_children[parent_id].append(child_id)

    descendants = compute_descendants_iterative(root_id, parent_to_children)
    descendants.add(root_id)

    with open(cache_file, 'wb') as f:
        pickle.dump(descendants, f)

    return descendants


def parse_owl_expression(expression, symptom_descendants):
    """Парсит OWL-выражение для извлечения связей с симптомами."""
    relations = []
    source_match = re.search(r':(\d+)\s*', expression)  # Упрощенный поиск sourceId
    if source_match and "363705008" in expression:
        source_id = source_match.group(1)
        for symptom_id in symptom_descendants:
            if f":{symptom_id}" in expression or symptom_id in expression:
                relations.append({
                    'sourceId': source_id,
                    'destinationId': symptom_id,
                    'typeId': '363705008'
                })
    return relations


def find_symptoms_for_disease(disease_concept_id, symptom_ids=None):
    """
    Находит симптомы для заданного заболевания и его потомков, включая OWL-аксиомы.

    Args:
        disease_concept_id (str): Идентификатор заболевания (например, '6142004' для Influenza).
        symptom_ids (list): Список ID симптомов для поиска (например, ['386661006'] для Fever).

    Returns:
        pandas.DataFrame: Таблица с симптомами (disease_id, disease_term, symptom_id, symptom_term, relation_name).
    """
    try:
        # Проверка активности концепта
        concepts_df = pd.read_csv(CONCEPTS_FILE, sep='\t', dtype=str)
        if disease_concept_id not in concepts_df[concepts_df['active'] == '1']['id'].values:
            print(f"Концепт {disease_concept_id} неактивен или не существует.")
            return pd.DataFrame(columns=['disease_id', 'disease_term', 'symptom_id', 'symptom_term', 'relation_name'])

        # Настройка базы
        conn = setup_database()
        if conn is None:
            return pd.DataFrame()

        # Загрузка терминов для типов отношений
        relation_types_dict = load_relation_type_terms()

        # Загрузка потомков заболевания
        disease_cache = INFLUENZA_CACHE if disease_concept_id == '6142004' else MEASLES_CACHE if disease_concept_id == '14189004' else f"{disease_concept_id}_descendants.pkl"
        disease_descendants = load_or_compute_descendants(disease_concept_id, disease_cache)
        print(f"Загружено потомков заболевания {disease_concept_id}: {len(disease_descendants)}")

        # Загрузка поддомена симптомов
        symptom_descendants = set()
        if symptom_ids:
            for symptom_id in symptom_ids:
                symptom_cache = FEVER_CACHE if symptom_id == '386661006' else f"{symptom_id}_descendants.pkl"
                descendants = load_or_compute_descendants(symptom_id, symptom_cache)
                symptom_descendants.update(descendants)
        else:
            symptom_descendants = load_or_compute_descendants('118234003', SYMPTOM_CACHE)  # Functional finding

        print(f"Загружено симптомов: {len(symptom_descendants)}")
        if '386661006' in symptom_descendants:
            print("Fever (386661006) включен в поддомен симптомов")

        # Диагностика: Проверка всех связей
        cursor = conn.cursor()
        query_all = """
        SELECT sourceId, destinationId, typeId
        FROM relationships
        WHERE sourceId IN ({}) AND active = '1'
        """.format(','.join('?' * len(disease_descendants)))
        cursor.execute(query_all, list(disease_descendants))
        all_relations = pd.DataFrame(cursor.fetchall(), columns=['sourceId', 'destinationId', 'typeId'])
        if not all_relations.empty:
            print(f"Все активные связи для {disease_concept_id} и его потомков (relationships):")
            print(all_relations)

        # Поиск отношений Has definitional manifestation, Due to и Associated with
        relation_types = ['363705008', '42752001',
                          '47429007']  # Has definitional manifestation, Due to, Associated with
        query = """
        SELECT sourceId, destinationId, typeId
        FROM relationships
        WHERE sourceId IN ({}) AND typeId IN ({}) AND active = '1'
        """.format(','.join('?' * len(disease_descendants)), ','.join('?' * len(relation_types)))
        cursor.execute(query, list(disease_descendants) + relation_types)
        relations_df = pd.DataFrame(cursor.fetchall(), columns=['sourceId', 'destinationId', 'typeId'])

        # Поиск в OWL-аксиомах
        print("Загрузка OWL-аксиом...")
        owl_df = pd.read_csv(OWL_FILE, sep='\t', dtype=str)
        owl_relations = owl_df[
            (owl_df['active'] == '1') &
            (owl_df['owlExpression'].str.contains('|'.join(disease_descendants), na=False)) &
            (owl_df['owlExpression'].str.contains('363705008', na=False))
            ][['referencedComponentId', 'owlExpression']]

        if not owl_relations.empty:
            print(f"Найдено OWL-аксиом для {disease_concept_id} и его потомков:")
            print(owl_relations)

        # Извлечение связей из OWL-аксиом
        owl_relations_list = []
        for _, row in owl_relations.iterrows():
            relations = parse_owl_expression(row['owlExpression'], symptom_descendants)
            owl_relations_list.extend(relations)

        owl_relations_df = pd.DataFrame(owl_relations_list)
        if not owl_relations_df.empty:
            print(f"Извлечено связей из OWL-аксиом: {len(owl_relations_df)}")

        # Объединение отношений
        relations_df = pd.concat([relations_df, owl_relations_df], ignore_index=True)

        if relations_df.empty:
            print(
                f"Нет связей Has definitional manifestation, Due to или Associated with для {disease_concept_id} и его потомков.")
            conn.close()
            return pd.DataFrame(columns=['disease_id', 'disease_term', 'symptom_id', 'symptom_term', 'relation_name'])

        # Фильтрация по симптомам
        relations_df = relations_df[relations_df['destinationId'].isin(symptom_descendants)]

        if relations_df.empty:
            print(f"Нет симптомов среди связанных концептов для {disease_concept_id} и его потомков.")
            conn.close()
            return pd.DataFrame(columns=['disease_id', 'disease_term', 'symptom_id', 'symptom_term', 'relation_name'])

        # Загрузка описаний
        print("Загрузка описаний...")
        descriptions_df = pd.read_csv(DESCRIPTIONS_FILE, sep='\t', dtype=str)
        descriptions_df = descriptions_df[descriptions_df['active'] == '1']

        # Названия заболеваний
        disease_terms = descriptions_df[
            descriptions_df['conceptId'].isin(relations_df['sourceId'])
        ][['conceptId', 'term']].drop_duplicates(subset=['conceptId'])

        # Названия симптомов
        symptom_terms = descriptions_df[
            descriptions_df['conceptId'].isin(relations_df['destinationId'])
        ][['conceptId', 'term']].drop_duplicates(subset=['conceptId'])

        # Названия отношений
        relation_names = descriptions_df[
            descriptions_df['conceptId'].isin(relation_types)
        ][['conceptId', 'term']].drop_duplicates()

        # Формирование результата
        result_df = relations_df.merge(
            disease_terms, left_on='sourceId', right_on='conceptId', how='left'
        ).merge(
            symptom_terms, left_on='destinationId', right_on='conceptId', how='left', suffixes=('_disease', '_symptom')
        ).merge(
            relation_names, left_on='typeId', right_on='conceptId', how='left'
        )

        result_df = result_df[['sourceId', 'term_disease', 'destinationId', 'term_symptom', 'term']]
        result_df.columns = ['disease_id', 'disease_term', 'symptom_id', 'symptom_term', 'relation_name']

        # Удаление строк с пустыми term_symptom
        result_df = result_df.dropna(subset=['symptom_term'])

        conn.close()
        return result_df

    except FileNotFoundError as e:
        print(f"Файл не найден: {e}")
        return pd.DataFrame()
    except Exception as e:
        print(f"Ошибка: {e}")
        return pd.DataFrame()


# Тестовый запуск
if __name__ == "__main__":
    # Тест для Influenza и Measles с Fever и его специфичными подтипами
    test_cases = [
        ("6142004", "Influenza", ["386661006", "762245004", "409609008"]),
        # Influenza -> Fever, High fever, Fever with chills
        ("14189004", "Measles", ["386661006", "762245004", "409609008"])
        # Measles -> Fever, High fever, Fever with chills
    ]

    for disease_id, disease_name, symptom_ids in test_cases:
        print(f"\nТестирование find_symptoms_for_disease для {disease_name} (SCTID: {disease_id})")
        symptoms_df = find_symptoms_for_disease(disease_id, symptom_ids)
        if not symptoms_df.empty:
            print(f"Симптомы для {disease_name} (SCTID: {disease_id}):")
            print(symptoms_df.to_string())
        else:
            print(f"Симптомы для {disease_name} (SCTID: {disease_id}) не найдены.")
