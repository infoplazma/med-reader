import pandas as pd
import os
from collections import deque

# --- Пути к файлам ---
DIR = r"D:\med_db\SnomedCT_ManagedServiceUS_PRODUCTION_US1000124_20250301T120000Z\Snapshot\Terminology"
RELATIONSHIPS_FILE = os.path.join(DIR, 'sct2_Relationship_Snapshot_US1000124_20250301.txt')


def has_ancestor(concept_id, target_ancestor_id):
    relationships_df = pd.read_csv(RELATIONSHIPS_FILE, sep='\t', dtype=str)
    relationships_df = relationships_df[
        (relationships_df['active'] == '1') &
        (relationships_df['typeId'] == '116680003')  # IS_A
        ]

    # Создаем словарь: child_id -> список parent_ids
    child_to_parents = {}
    for _, row in relationships_df.iterrows():
        child_id = row['sourceId']
        parent_id = row['destinationId']
        if child_id not in child_to_parents:
            child_to_parents[child_id] = []
        child_to_parents[child_id].append(parent_id)

    # BFS для поиска пути вверх
    visited = set()
    queue = deque([concept_id])

    while queue:
        current_id = queue.popleft()
        if current_id == target_ancestor_id:
            return True
        if current_id in visited:
            continue
        visited.add(current_id)
        parents = child_to_parents.get(current_id, [])
        queue.extend(parents)

    return False


def is_disease_concept(concept_id):
    try:
        disease_id = '64572001'
        is_disease = has_ancestor(concept_id, disease_id)

        return {
            "conceptId": concept_id,
            "isDisease": is_disease,
            "message": f"Концепт {concept_id} {'относится' if is_disease else 'НЕ относится'} к домену Disease."
        }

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