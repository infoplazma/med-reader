import pandas as pd
import os
import pickle

# Пути к файлам
DIR = r"D:\med_db\SnomedCT_ManagedServiceUS_PRODUCTION_US1000124_20250301T120000Z\Snapshot\Terminology"
RELATIONSHIPS_FILE = os.path.join(DIR, 'sct2_Relationship_Snapshot_US1000124_20250301.txt')
CACHE_FILE = "disease_descendants.pkl"

level = 0
passed = 0


def get_descendants(root_id, relationships_df):
    global passed, level

    level += 1
    descendants = set()
    children = relationships_df[relationships_df['destinationId'] == root_id]['sourceId'].tolist()
    descendants.update(children)
    for child in children:
        descendants.update(get_descendants(child, relationships_df))
    level -= 1
    passed += 1
    print(f"\r{passed = }  {level = }", end="")
    return descendants


def load_or_compute_descendants(disease_id='64572001'):
    # Проверяем, есть ли кэш
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, 'rb') as f:
            return pickle.load(f)

    # Вычисляем потомков
    relationships_df = pd.read_csv(RELATIONSHIPS_FILE, sep='\t', dtype=str)
    relationships_df = relationships_df[
        (relationships_df['active'] == '1') &
        (relationships_df['typeId'] == '116680003')  # IS_A
        ]
    descendants = get_descendants(disease_id, relationships_df)
    descendants.add(disease_id)

    # Сохраняем кэш
    with open(CACHE_FILE, 'wb') as f:
        pickle.dump(descendants, f)

    return descendants


def is_disease_concept(concept_id):
    try:
        # Загружаем или вычисляем потомков Disease
        disease_descendants = load_or_compute_descendants()

        # Проверка
        if concept_id in disease_descendants:
            return {"conceptId": concept_id, "isDisease": True,
                    "message": f"Концепт {concept_id} относится к домену Disease."}
        else:
            return {"conceptId": concept_id, "isDisease": False,
                    "message": f"Концепт {concept_id} НЕ относится к домену Disease."}

    except FileNotFoundError as e:
        return {"error": f"Файл не найден: {e}"}
    except Exception as e:
        return {"error": f"Ошибка: {e}"}


# Пример использования
if __name__ == "__main__":
    concept_id = "186720004"
    print(f"Проверка для conceptId: {concept_id}")
    result = is_disease_concept(concept_id)
    print(f"Результат: {result}")
