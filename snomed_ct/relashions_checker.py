import pandas as pd
import sqlite3
import os
import pickle

# Пути к файлам
DIR = r"D:\med_db\SnomedCT_ManagedServiceUS_PRODUCTION_US1000124_20250301T120000Z\Snapshot\Terminology"
RELATIONSHIPS_FILE = os.path.join(DIR, 'sct2_Relationship_Snapshot_US1000124_20250301.txt')
DESCRIPTIONS_FILE = os.path.join(DIR, 'sct2_Description_Snapshot-en_US1000124_20250301.txt')
DB_FILE = "snomed_relations.db"
RELATION_TYPES_CACHE = "relation_types_cache.pkl"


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
    """Загружает или кэширует термины для типов отношений, используемых в sct2_Relationship_Snapshot."""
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


def find_relations_for_concept(concept_id):
    """
    Выводит все отношения для заданного концепта.

    Args:
        concept_id (str): Идентификатор концепта (например, '195967001' для Asthma).

    Returns:
        pandas.DataFrame: Таблица с отношениями (sourceId, source_term, destinationId, destination_term, typeId, type_term, active).
    """
    try:
        # Настройка базы
        conn = setup_database()
        cursor = conn.cursor()

        # Загрузка терминов для типов отношений
        relation_types_dict = load_relation_type_terms()

        # Поиск всех отношений для концепта
        query = """
        SELECT sourceId, destinationId, typeId, active
        FROM relationships
        WHERE sourceId = ?
        """
        relations_df = pd.read_sql(query, conn, params=(concept_id,))

        if relations_df.empty:
            print(f"Отношения для conceptId {concept_id} не найдены.")
            conn.close()
            return pd.DataFrame(
                columns=['sourceId', 'source_term', 'destinationId', 'destination_term', 'typeId', 'type_term',
                         'active'])

        # Загрузка описаний
        print("Загрузка описаний...")
        descriptions_df = pd.read_csv(DESCRIPTIONS_FILE, sep='\t', dtype=str)
        descriptions_df = descriptions_df[descriptions_df['active'] == '1']

        # Названия для sourceId (предпочитаем FSN)
        source_terms = descriptions_df[
            (descriptions_df['conceptId'] == concept_id) &
            (descriptions_df['typeId'] == '900000000000003001')  # FSN
            ][['conceptId', 'term']].drop_duplicates(subset=['conceptId'])

        if source_terms.empty:
            source_terms = descriptions_df[
                (descriptions_df['conceptId'] == concept_id) &
                (descriptions_df['typeId'] == '900000000000013009')  # Synonym
                ][['conceptId', 'term']].drop_duplicates(subset=['conceptId'])

        # Названия для destinationId (предпочитаем FSN)
        destination_terms = descriptions_df[
            (descriptions_df['conceptId'].isin(relations_df['destinationId'])) &
            (descriptions_df['typeId'] == '900000000000003001')  # FSN
            ][['conceptId', 'term']].drop_duplicates(subset=['conceptId'])

        if not destination_terms['conceptId'].isin(relations_df['destinationId']).all():
            synonym_terms = descriptions_df[
                (descriptions_df['conceptId'].isin(relations_df['destinationId'])) &
                (descriptions_df['typeId'] == '900000000000013009')  # Synonym
                ][['conceptId', 'term']].drop_duplicates(subset=['conceptId'])
            destination_terms = pd.concat([destination_terms, synonym_terms]).drop_duplicates(subset=['conceptId'])

        # Формирование результата
        result_df = relations_df.merge(
            source_terms, left_on='sourceId', right_on='conceptId', how='left'
        ).merge(
            destination_terms, left_on='destinationId', right_on='conceptId', how='left',
            suffixes=('_source', '_destination')
        )

        # Добавление терминов для typeId
        result_df['type_term'] = result_df['typeId'].map(relation_types_dict).fillna('Unknown')

        result_df = result_df[
            ['sourceId', 'term_source', 'destinationId', 'term_destination', 'typeId', 'type_term', 'active']]
        result_df.columns = ['sourceId', 'source_term', 'destinationId', 'destination_term', 'typeId', 'type_term',
                             'active']

        conn.close()
        return result_df

    except FileNotFoundError as e:
        print(f"Файл не найден: {e}")
        return pd.DataFrame()
    except Exception as e:
        print(f"Ошибка: {e}")
        return pd.DataFrame()


def find_all_relations_in_release():
    """
    Выводит все отношения в текущем релизе SNOMED CT.

    Returns:
        pandas.DataFrame: Таблица с отношениями (sourceId, source_term, destinationId, destination_term, typeId, type_term, active).
    """
    try:
        # Настройка базы
        conn = setup_database()
        cursor = conn.cursor()

        # Загрузка терминов для типов отношений
        relation_types_dict = load_relation_type_terms()

        # Поиск всех отношений
        query = """
        SELECT sourceId, destinationId, typeId, active
        FROM relationships
        """
        relations_df = pd.read_sql(query, conn)

        if relations_df.empty:
            print("Отношения в релизе не найдены.")
            conn.close()
            return pd.DataFrame(
                columns=['sourceId', 'source_term', 'destinationId', 'destination_term', 'typeId', 'type_term',
                         'active'])

        # Загрузка описаний
        print("Загрузка описаний...")
        descriptions_df = pd.read_csv(DESCRIPTIONS_FILE, sep='\t', dtype=str)
        descriptions_df = descriptions_df[descriptions_df['active'] == '1']

        # Названия для sourceId (предпочитаем FSN)
        source_terms = descriptions_df[
            (descriptions_df['conceptId'].isin(relations_df['sourceId'])) &
            (descriptions_df['typeId'] == '900000000000003001')  # FSN
            ][['conceptId', 'term']].drop_duplicates(subset=['conceptId'])

        if not source_terms['conceptId'].isin(relations_df['sourceId']).all():
            synonym_terms = descriptions_df[
                (descriptions_df['conceptId'].isin(relations_df['sourceId'])) &
                (descriptions_df['typeId'] == '900000000000013009')  # Synonym
                ][['conceptId', 'term']].drop_duplicates(subset=['conceptId'])
            source_terms = pd.concat([source_terms, synonym_terms]).drop_duplicates(subset=['conceptId'])

        # Названия для destinationId (предпочитаем FSN)
        destination_terms = descriptions_df[
            (descriptions_df['conceptId'].isin(relations_df['destinationId'])) &
            (descriptions_df['typeId'] == '900000000000003001')  # FSN
            ][['conceptId', 'term']].drop_duplicates(subset=['conceptId'])

        if not destination_terms['conceptId'].isin(relations_df['destinationId']).all():
            synonym_terms = descriptions_df[
                (descriptions_df['conceptId'].isin(relations_df['destinationId'])) &
                (descriptions_df['typeId'] == '900000000000013009')  # Synonym
                ][['conceptId', 'term']].drop_duplicates(subset=['conceptId'])
            destination_terms = pd.concat([destination_terms, synonym_terms]).drop_duplicates(subset=['conceptId'])

        # Формирование результата
        result_df = relations_df.merge(
            source_terms, left_on='sourceId', right_on='conceptId', how='left'
        ).merge(
            destination_terms, left_on='destinationId', right_on='conceptId', how='left',
            suffixes=('_source', '_destination')
        )

        # Добавление терминов для typeId
        result_df['type_term'] = result_df['typeId'].map(relation_types_dict).fillna('Unknown')

        result_df = result_df[
            ['sourceId', 'term_source', 'destinationId', 'term_destination', 'typeId', 'type_term', 'active']]
        result_df.columns = ['sourceId', 'source_term', 'destinationId', 'destination_term', 'typeId', 'type_term',
                             'active']

        conn.close()
        return result_df

    except FileNotFoundError as e:
        print(f"Файл не найден: {e}")
        return pd.DataFrame()
    except Exception as e:
        print(f"Ошибка: {e}")
        return pd.DataFrame()


def get_relation_types_dict():
    """
    Возвращает словарь с парами conceptId: type_term для всех типов отношений в релизе.

    Returns:
        dict: Словарь {conceptId: type_term}.
    """
    try:
        # Загрузка терминов для типов отношений
        relation_types_dict = load_relation_type_terms()

        print(f"Найдено типов отношений: {len(relation_types_dict)}")
        relation_types_dict = dict(zip(relation_types_dict.values(), relation_types_dict.keys()))
        return relation_types_dict

    except FileNotFoundError as e:
        print(f"Файл не найден: {e}")
        return {}
    except Exception as e:
        print(f"Ошибка: {e}")
        return {}


# Тестовый запуск
if __name__ == "__main__":
    from pprint import pprint
    # Тест для find_relations_for_concept
    CONCEPT_IDS = {
        "195967001": "Asthma",
        "389145006": "Allergic asthma (disorder)",
        "233678006": "Childhood asthma (disorder)",
        "409663006": "Cough variant asthma (disorder)",
        "788062371000119104": "Acute cough (finding)",
        "59994004": "Hacking cough (finding)",
        "62427007": "Bovine cough (finding)",
        "13645005": "Chronic obstructive pulmonary disease",
        "32398004": "Bronchitis (disorder)",
        "61582004": "Allergic rhinitis (disorder)",
        "84114007": "Heart failure (disorder)"
    }

    for concept_id, term in CONCEPT_IDS.items():
        print(f"\nТестирование find_relations_for_concept для '{term}' SCTID:{concept_id}")
        relations_df = find_relations_for_concept(concept_id)
        if not relations_df.empty:
            print(f"Найдено отношений: {len(relations_df)}")
            print(relations_df.to_string())
            print("-"*160)
        else:
            print(f"Отношения для conceptId {concept_id} не найдены.")

    # Тест для find_all_relations_in_release
    print("\nТестирование find_all_relations_in_release")
    all_relations_df = find_all_relations_in_release()
    if not all_relations_df.empty:
        print(f"Найдено отношений в релизе: {len(all_relations_df)}")
        print(all_relations_df.head())
    else:
        print("Отношения в релизе не найдены.")

    # Тест для get_relation_types_dict
    print("\nТестирование get_relation_types_dict")
    relation_types_dict = get_relation_types_dict()
    if relation_types_dict:
        print(f"Словарь типов отношений (первые 5 пар): {dict(list(relation_types_dict.items())[:5])}")
        pprint(relation_types_dict, width=120)
    else:
        print("Словарь типов отношений не создан.")
