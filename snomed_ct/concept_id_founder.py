import pandas as pd
import os

# --- Пути к файлам ---
DIR = r"D:\med_db\SnomedCT_ManagedServiceUS_PRODUCTION_US1000124_20250301T120000Z\Snapshot\Terminology"
CONCEPTS_FILE = os.path.join(DIR, 'sct2_Concept_Snapshot_US1000124_20250301.txt')
DESCRIPTIONS_FILE = os.path.join(DIR, 'sct2_Description_Snapshot-en_US1000124_20250301.txt')
RELATIONSHIPS_FILE = os.path.join(DIR, 'sct2_Relationship_Snapshot_US1000124_20250301.txt')


def find_disease_concept_id(disease_name):
    """
    Простой поиск conceptId по названию заболевания с приоритетом FSN.

    Args:
        disease_name (str): Название заболевания (например, "Pneumonia").

    Returns:
        dict: Словарь с ключами 'conceptId' и 'term' или сообщение об ошибке.
    """
    try:
        # Чтение файла описаний
        print(f"Reading description file...'{os.path.abspath(DESCRIPTIONS_FILE)}'")
        descriptions_df = pd.read_csv(DESCRIPTIONS_FILE, sep='\t', dtype=str)

        # Поиск активных записей с приоритетом FSN
        matching_descriptions = descriptions_df[
            (descriptions_df['active'] == '1') &
            (descriptions_df['term'].str.contains(disease_name, case=False, na=False)) &
            (descriptions_df['typeId'] == '900000000000003001')  # FSN
            ][['conceptId', 'term', 'typeId']].drop_duplicates(subset=['conceptId', 'term'])

        # Если FSN не найдено, ищем синонимы
        if matching_descriptions.empty:
            matching_descriptions = descriptions_df[
                (descriptions_df['active'] == '1') &
                (descriptions_df['term'].str.contains(disease_name, case=False, na=False)) &
                (descriptions_df['typeId'] == '900000000000013009')  # Synonym
                ][['conceptId', 'term', 'typeId']].drop_duplicates(subset=['conceptId'])

        if matching_descriptions.empty:
            return {"error": f"Заболевание '{disease_name}' не найдено."}

        # Возвращаем первый результат
        result = matching_descriptions.iloc[0]
        print(result)
        return {
            "conceptId": result['conceptId'],
            "term": result['term'],
            "typeId": result['typeId']
        }

    except FileNotFoundError:
        return {"error": f"Файл '{DESCRIPTIONS_FILE}' не найден."}
    except Exception as e:
        return {"error": f"Ошибка: {e}"}


# Пример использования
if __name__ == "__main__":
    disease = "Pneumonia"
    result = find_disease_concept_id(disease)
    print(f"Заболевание: {disease}")
    print(f"Результат: {result}")