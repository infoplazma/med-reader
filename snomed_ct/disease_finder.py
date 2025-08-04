import pandas as pd
import os

# --- Пути к файлам ---
DIR = r"D:\med_db\SnomedCT_ManagedServiceUS_PRODUCTION_US1000124_20250301T120000Z\Snapshot\Terminology"
CONCEPTS_FILE = os.path.join(DIR, 'sct2_Concept_Snapshot_US1000124_20250301.txt')
DESCRIPTIONS_FILE = os.path.join(DIR, 'sct2_Description_Snapshot-en_US1000124_20250301.txt')
RELATIONSHIPS_FILE = os.path.join(DIR, 'sct2_Relationship_Snapshot_US1000124_20250301.txt')


def find_disease_concept_id(disease_name, exact_match=False):
    """
    Находит conceptId по названию заболевания в SNOMED CT US Edition.

    Args:
        disease_name (str): Название заболевания (например, "Pneumonia").

    Returns:
        dict: Словарь с ключами 'conceptId' и 'term' или сообщение об ошибке.
    """

    try:
        # Чтение файла описаний
        descriptions_df = pd.read_csv(DESCRIPTIONS_FILE, sep='\t', dtype=str)
        # Фильтрация активных описаний с названием заболевания (регистронезависимо)
        if exact_match:
            matching_descriptions = descriptions_df[
                (descriptions_df['active'] == '1') &
                (descriptions_df['term'].str.lower() == disease_name.lower()) &
                (descriptions_df['typeId'] == '900000000000003001')  # Fully Specified Name
                ][['conceptId', 'term']]
        else:
            matching_descriptions = descriptions_df[
                (descriptions_df['active'] == '1') &
                (descriptions_df['term'].str.contains(disease_name, case=False, na=False))
                ][['conceptId', 'term']]

        if matching_descriptions.empty:
            return {"error": f"Заболевание '{disease_name}' не найдено."}

        print(f"\t{matching_descriptions.to_dict()}")

        # Чтение файла концептов
        concepts_df = pd.read_csv(CONCEPTS_FILE, sep='\t', dtype=str)
        # Фильтрация активных концептов
        concepts_df = concepts_df[concepts_df['active'] == '1']

        # Чтение файла отношений
        relationships_df = pd.read_csv(RELATIONSHIPS_FILE, sep='\t', dtype=str)
        # Фильтрация активных IS_A отношений
        relationships_df = relationships_df[
            (relationships_df['active'] == '1') &
            (relationships_df['typeId'] == '116680003')  # IS_A
            ]

        # Функция для поиска всех потомков концепта Disease (64572001)
        def get_descendants(concept_id, relationships_df):
            descendants = set()
            children = relationships_df[relationships_df['destinationId'] == concept_id]['sourceId'].tolist()
            descendants.update(children)
            for child in children:
                descendants.update(get_descendants(child, relationships_df))
            return descendants

        # Получаем всех потомков Disease
        disease_id = '64572001'
        disease_descendants = get_descendants(disease_id, relationships_df)
        disease_descendants.add(disease_id)  # Добавляем сам Disease

        # Фильтрация концептов, которые являются Disease
        matching_diseases = matching_descriptions[
            matching_descriptions['conceptId'].isin(disease_descendants) &
            matching_descriptions['conceptId'].isin(concepts_df['id'])
            ].drop_duplicates(subset=['conceptId'])

        if matching_diseases.empty:
            return {"error": f"Заболевание '{disease_name}' не относится к домену Disease."}

        # Возвращаем первый найденный conceptId и термин
        result = matching_diseases.iloc[0]
        return {
            "conceptId": result['conceptId'],
            "term": result['term']
        }

    except FileNotFoundError as e:
        return {"error": f"Файл не найден: {e}"}
    except Exception as e:
        return {"error": f"Ошибка: {e}"}


# Пример использования
if __name__ == "__main__":
    # Тест функции
    test_diseases = ["Pneumonia", "Asthma", "NonexistentDisease"]
    for disease in test_diseases:
        print(f"Заболевание: {disease}")
        result = find_disease_concept_id(disease, exact_match=True)
        print(f"Результат: {result}\n")
