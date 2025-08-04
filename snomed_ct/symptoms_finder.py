import pandas as pd
import sqlite3
import os
import pickle
from collections import deque

# Пути к файлам
DIR = r"D:\med_db\SnomedCT_ManagedServiceUS_PRODUCTION_US1000124_20250301T120000Z\Snapshot\Terminology"
CONCEPTS_FILE = os.path.join(DIR, 'sct2_Concept_Snapshot_US1000124_20250301.txt')
DESCRIPTIONS_FILE = os.path.join(DIR, 'sct2_Description_Snapshot-en_US1000124_20250301.txt')
RELATIONSHIPS_FILE = os.path.join(DIR, 'sct2_Relationship_Snapshot_US1000124_20250301.txt')

SYMPTOM_CONCEPT_ID = "404684003"
DB_FILE = "snomed.db"
SYMPTOM_CACHE = "symptom_descendants.pkl"

passed = 0


def compute_descendants_iterative(root_id, parent_to_children):
    """Итеративный поиск потомков концепта."""
    global passed

    print("descendants searching...")
    descendants = set()
    queue = deque([root_id])
    while queue:
        parent_id = queue.popleft()
        children = parent_to_children.get(parent_id, [])
        descendants.update(children)
        queue.extend(children)
        passed += 1
        print(f"\rpassed:{passed}", end="")
    print()
    return descendants


def load_or_compute_symptom_descendants():
    """Загружает или вычисляет потомков Symptom (SYMPTOM_CONCEPT_ID)."""
    if os.path.exists(SYMPTOM_CACHE):
        with open(SYMPTOM_CACHE, 'rb') as f:
            return pickle.load(f)

    # Чтение и фильтрация IS_A отношений
    print("relationships file loading...")
    relationships_df = pd.read_csv(RELATIONSHIPS_FILE, sep='\t', dtype=str)
    is_a_df = relationships_df[
        (relationships_df['active'] == '1') &
        (relationships_df['typeId'] == '116680003')  # IS_A
        ]

    # Создание словаря parent_id -> children_ids
    print("parent_id -> children_ids dict creating...")
    parent_to_children = is_a_df.groupby('destinationId')['sourceId'].apply(list).to_dict()

    # Вычисление потомков
    descendants = compute_descendants_iterative(SYMPTOM_CONCEPT_ID, parent_to_children)
    descendants.add(SYMPTOM_CONCEPT_ID)  # Symptom

    # Сохранение кэша
    with open(SYMPTOM_CACHE, 'wb') as f:
        pickle.dump(descendants, f)

    return descendants


def setup_database():
    """Настраивает SQLite базу с отношениями."""
    # Проверяем существование файла базы
    db_exists = os.path.exists(DB_FILE)

    # Подключаемся к базе
    conn = sqlite3.connect(DB_FILE)
    if db_exists:
        return conn

    # Загрузка отношений
    print("relationships file loading...")
    relationships_df = pd.read_csv(RELATIONSHIPS_FILE, sep='\t', dtype=str)
    relationships_df = relationships_df[relationships_df['active'] == '1']
    relationships_df.to_sql('relationships', conn, if_exists='replace', index=False)

    # Создание индексов
    cursor = conn.cursor()
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_sourceId ON relationships(sourceId)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_destinationId ON relationships(destinationId)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_typeId ON relationships(typeId)")

    return conn


def find_symptoms_for_disease(disease_concept_id):
    """
    Находит симптомы для заданного заболевания по conceptId.

    Args:
        disease_concept_id (str): Идентификатор заболевания (например, '195967001' для Asthma).

    Returns:
        pandas.DataFrame: Таблица с симптомами (conceptId, term, relation_name).
    """
    try:
        # Настройка базы
        conn = setup_database()

        # Загрузка потомков Symptom
        symptom_descendants = load_or_compute_symptom_descendants()
        print(f"symptom descendants loaded: {len(symptom_descendants)}")

        # Поиск отношений, где sourceId — заболевание, а destinationId — симптом
        query = """
        SELECT sourceId, destinationId, typeId
        FROM relationships
        WHERE sourceId = ? AND typeId = '363705008'  -- Has definitional manifestation
        """
        relations_df = pd.read_sql(query, conn, params=(disease_concept_id,))

        # Фильтрация по симптомам
        relations_df = relations_df[relations_df['destinationId'].isin(symptom_descendants)]

        if relations_df.empty:
            conn.close()
            return pd.DataFrame(columns=['disease_id', 'symptom_id', 'symptom_term', 'relation_name'])

        # Загрузка названий симптомов
        print("descriptions file loading...")
        descriptions_df = pd.read_csv(DESCRIPTIONS_FILE, sep='\t', dtype=str)
        descriptions_df = descriptions_df[descriptions_df['active'] == '1']

        # Соединение с названиями симптомов
        symptom_terms = descriptions_df[
            descriptions_df['conceptId'].isin(relations_df['destinationId'])
        ][['conceptId', 'term']].drop_duplicates(subset=['conceptId'])

        # Соединение с названиями отношений
        relation_names = descriptions_df[
            descriptions_df['conceptId'] == '363705008'
            ][['conceptId', 'term']].drop_duplicates()

        # Формирование результата
        result_df = relations_df.merge(
            symptom_terms, left_on='destinationId', right_on='conceptId', how='left'
        ).merge(
            relation_names, left_on='typeId', right_on='conceptId', how='left', suffixes=('_symptom', '_relation')
        )

        result_df = result_df[['sourceId', 'destinationId', 'term_symptom', 'term_relation']]
        result_df.columns = ['disease_id', 'symptom_id', 'symptom_term', 'relation_name']

        conn.close()
        return result_df

    except FileNotFoundError as e:
        print(f"Файл не найден: {e}")
        return pd.DataFrame()
    except Exception as e:
        print(f"Ошибка: {e}")
        return pd.DataFrame()


# Пример использования
if __name__ == "__main__":
    disease_id = "195967001"  # Asthma
    symptoms_df = find_symptoms_for_disease(disease_id)
    if not symptoms_df.empty:
        print(f"Симптомы для заболевания (conceptId: {disease_id}):")
        print(symptoms_df)
    else:
        print(f"Симптомы для conceptId {disease_id} не найдены.")