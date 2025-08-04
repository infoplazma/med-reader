import os
import pandas as pd
import pickle

# Путь к файлу
DIR = r"D:\med_db\SnomedCT_ManagedServiceUS_PRODUCTION_US1000124_20250301T120000Z\Snapshot\Terminology"
RELATIONSHIPS_FILE = os.path.join(DIR, 'sct2_Relationship_Snapshot_US1000124_20250301.txt')
CACHE_FILE = "disease_descendants.pkl"
MAX_REL = 3537158

passed = 0


def get_descendants(root_id, parent_to_children):
    global passed, MAX_REL

    descendants = set()
    children = parent_to_children.get(root_id, [])
    descendants.update(children)
    for child in children:
        descendants.update(get_descendants(child, parent_to_children))
    passed += 1
    print(f"\r{MAX_REL}: {passed}", end="")
    return descendants


def load_or_compute_symptom_descendants():
    try:
        # Проверяем, есть ли кэш
        if os.path.exists(CACHE_FILE):
            with open(CACHE_FILE, 'rb') as f:
                disease_descendants = pickle.load(f)
            print(f"cash loaded from: {os.path.abspath(CACHE_FILE)}")
            return disease_descendants
        else:
            # Чтение файла отношений
            print("Loading...")
            relationships_df = pd.read_csv(RELATIONSHIPS_FILE, sep='\t', dtype=str)
            relationships_df = relationships_df[
                (relationships_df['active'] == '1') &
                (relationships_df['typeId'] == '116680003')  # IS_A
                ]

            # Создаем словарь: parent_id -> список children_ids
            print("Creating...")
            df_len = relationships_df.size
            i = 0
            parent_to_children = {}
            for _, row in relationships_df.iterrows():
                parent_id = row['destinationId']
                child_id = row['sourceId']
                if parent_id not in parent_to_children:
                    parent_to_children[parent_id] = []
                parent_to_children[parent_id].append(child_id)
                i += 1
                print(f"\r{i}:{df_len}", end="")

        # Получаем потомков Disease
        disease_id = '64572001'
        print("Searching...")
        disease_descendants = get_descendants(disease_id, parent_to_children)
        disease_descendants.add(disease_id)

        # Сохраняем кэш
        with open(CACHE_FILE, 'wb') as f:
            pickle.dump(disease_descendants, f)
        print(f"\ncash saved: {os.path.abspath(CACHE_FILE)}")

        return disease_descendants

    except FileNotFoundError as e:
        return {"error": f"Файл не найден: {e}"}
    except Exception as e:
        return {"error": f"Ошибка: {e}"}


def is_disease_concept(concept_id):
    disease_descendants = load_or_compute_symptom_descendants()
    # Проверка
    if concept_id in disease_descendants:
        return {"conceptId": concept_id, "isDisease": True,
                "message": f"Концепт {concept_id} относится к домену Disease."}
    else:
        return {"conceptId": concept_id, "isDisease": False,
                "message": f"Концепт {concept_id} НЕ относится к домену Disease."}


# Пример использования
if __name__ == "__main__":
    CONCEPT_ID = "195967001"
    result = is_disease_concept(CONCEPT_ID)
    print()
    print(f"Проверка для conceptId: {CONCEPT_ID}")
    print(f"Результат: {result}")
