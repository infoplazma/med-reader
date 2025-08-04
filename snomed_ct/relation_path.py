import pandas as pd
import sqlite3
import os
import pickle
from collections import deque
import json

# Пути к файлам
DIR = r"D:\med_db\SnomedCT_InternationalRF2_PRODUCTION_20250401T120000Z\Snapshot\Terminology"
RELATIONSHIPS_FILE = os.path.join(DIR, 'sct2_Relationship_Snapshot_INT_20250401.txt')
DESCRIPTIONS_FILE = os.path.join(DIR, 'sct2_Description_Snapshot-en_INT_20250401.txt')
DB_FILE = "snomed_relations_international.db"
RELATION_TYPES_CACHE = "relation_types_cache_international.pkl"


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


def load_concept_terms(concept_ids):
    """Загружает термины для заданных conceptId."""
    descriptions_df = pd.read_csv(DESCRIPTIONS_FILE, sep='\t', dtype=str)
    descriptions_df = descriptions_df[descriptions_df['active'] == '1']

    terms = descriptions_df[
        (descriptions_df['conceptId'].isin(concept_ids)) &
        (descriptions_df['typeId'] == '900000000000003001')  # FSN
        ][['conceptId', 'term']].drop_duplicates(subset=['conceptId'])

    if not terms['conceptId'].isin(concept_ids).all():
        synonym_terms = descriptions_df[
            (descriptions_df['conceptId'].isin(concept_ids)) &
            (descriptions_df['typeId'] == '900000000000013009')  # Synonym
            ][['conceptId', 'term']].drop_duplicates(subset=['conceptId'])
        terms = pd.concat([terms, synonym_terms]).drop_duplicates(subset=['conceptId'])

    return dict(zip(terms['conceptId'], terms['term']))


def find_relation_path(source_concept_id, target_concept_id):
    """
    Находит путь отношений между двумя концептами и возвращает JSON с цепочкой концептов и отношений.

    Args:
        source_concept_id (str): Идентификатор начального концепта (например, '195967001').
        target_concept_id (str): Идентификатор целевого концепта (например, '49727002').

    Returns:
        str: JSON-строка с цепочкой концептов и отношений.
    """
    try:
        # Настройка базы
        conn = setup_database()
        cursor = conn.cursor()

        # Загрузка всех отношений
        query = """
        SELECT sourceId, destinationId, typeId, active
        FROM relationships
        """
        relations_df = pd.read_sql(query, conn)

        # Создание графа отношений
        graph = {}
        for _, row in relations_df.iterrows():
            source_id = row['sourceId']
            dest_id = row['destinationId']
            type_id = row['typeId']
            active = row['active']
            if source_id not in graph:
                graph[source_id] = []
            graph[source_id].append((dest_id, type_id, active))

        # Поиск пути с помощью BFS
        queue = deque([(source_concept_id, [(source_concept_id, None, None, None)])])
        visited = set([source_concept_id])

        while queue:
            current_id, path = queue.popleft()
            if current_id == target_concept_id:
                # Формирование пути
                nodes = set()
                edges = []
                for node_id, type_id, type_term, active in path:
                    if node_id:
                        nodes.add(node_id)
                    if type_id:
                        prev_node = path[path.index((node_id, type_id, type_term, active)) - 1][0]
                        edges.append({
                            "sourceId": prev_node,
                            "destinationId": node_id,
                            "typeId": type_id,
                            "type_term": type_term,
                            "active": active
                        })

                # Загрузка терминов для концептов
                concept_terms = load_concept_terms(nodes)

                # Формирование JSON
                result = {
                    "path": {
                        "nodes": [
                            {"conceptId": node_id, "term": concept_terms.get(node_id, "Unknown")}
                            for node_id in nodes
                        ],
                        "edges": edges
                    }
                }
                conn.close()
                return json.dumps(result, indent=2)

            for neighbor_id, type_id, active in graph.get(current_id, []):
                if neighbor_id not in visited:
                    visited.add(neighbor_id)
                    relation_types_dict = load_relation_type_terms()
                    type_term = relation_types_dict.get(type_id, "Unknown")
                    new_path = path + [(neighbor_id, type_id, type_term, active)]
                    queue.append((neighbor_id, new_path))

        conn.close()
        return json.dumps({"error": f"No path found between {source_concept_id} and {target_concept_id}"}, indent=2)

    except FileNotFoundError as e:
        return json.dumps({"error": f"File not found: {e}"}, indent=2)
    except Exception as e:
        return json.dumps({"error": f"Error: {e}"}, indent=2)


# Тестовый запуск
if __name__ == "__main__":
    # Тест для find_relation_path
    test_cases = [
        ("233687002", "49727002"),  # Colophony asthma (disorder) -> Cough
        ("389145006", "106182000"),  # Allergic asthma -> Immune system finding
        ("61582004", "55985003"),  # Allergic rhinitis -> Atopic reaction (disorder)
        ("84114007", "267036007")  # Heart failure -> Dyspnea
    ]

    for source_id, target_id in test_cases:
        print(f"\nТестирование find_relation_path от {source_id} до {target_id}")
        result = find_relation_path(source_id, target_id)
        print(result)
