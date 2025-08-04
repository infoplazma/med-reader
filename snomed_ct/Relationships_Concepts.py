import os
import pandas as pd

# --- Пути к файлам ---
DIR = r"D:\med_db\SnomedCT_ManagedServiceUS_PRODUCTION_US1000124_20250301T120000Z\Snapshot\Terminology"
CONCEPTS_FILE = os.path.join(DIR, 'sct2_Concept_Snapshot_US1000124_20250301.txt')
DESCRIPTIONS_FILE = os.path.join(DIR, 'sct2_Description_Snapshot-en_US1000124_20250301.txt')
RELATIONSHIPS_FILE = os.path.join(DIR, 'sct2_Relationship_Snapshot_US1000124_20250301.txt')

# --- Проверка 1: Поиск терминов с "cough" в sct2_Description_Snapshot ---
print("Проверка 1: Поиск терминов, содержащих 'cough'")
# Чтение файла описаний
descriptions_df = pd.read_csv(DESCRIPTIONS_FILE, sep='\t', dtype=str)
# Фильтрация активных описаний с "cough" (регистронезависимо)
cough_descriptions = descriptions_df[
    (descriptions_df['active'] == '1') &
    (descriptions_df['term'].str.contains('cough', case=False, na=False))
    ]

# Вывод результатов
if not cough_descriptions.empty:
    print(f"Найдено {len(cough_descriptions)} терминов с 'cough':")
    for _, row in cough_descriptions[['conceptId', 'term']].drop_duplicates().iterrows():
        print(f"Concept ID: {row['conceptId']}, Term: {row['term']}")
else:
    print("Термины с 'cough' не найдены в sct2_Description_Snapshot.")

# --- Проверка 2: Связь концептов с "Clinical finding" ---
print("\nПроверка 2: Связь концептов с 'Clinical finding'")
# Чтение файла отношений
relationships_df = pd.read_csv(RELATIONSHIPS_FILE, sep='\t', dtype=str)
# Фильтрация активных отношений типа "IS_A"
relationships_df = relationships_df[
    (relationships_df['active'] == '1') &
    (relationships_df['typeId'] == '116680003')  # IS_A relationship
    ]


# Функция для поиска всех потомков концепта
def get_descendants(concept_id, relationships_df):
    descendants = set()
    children = relationships_df[relationships_df['destinationId'] == concept_id]['sourceId'].tolist()
    descendants.update(children)
    for child in children:
        descendants.update(get_descendants(child, relationships_df))
    return descendants


# ID концепта "Clinical finding"
clinical_finding_id = '404684003'
clinical_finding_descendants = get_descendants(clinical_finding_id, relationships_df)
clinical_finding_descendants.add(clinical_finding_id)  # Добавляем саму концепцию

# Проверка, какие концепты с "cough" связаны с "Clinical finding"
if not cough_descriptions.empty:
    cough_concepts = cough_descriptions['conceptId'].unique()
    related_to_clinical_finding = [cid for cid in cough_concepts if cid in clinical_finding_descendants]

    if related_to_clinical_finding:
        print(f"Найдено {len(related_to_clinical_finding)} концептов, связанных с 'Clinical finding':")
        # Соединяем с описаниями для вывода терминов
        related_df = cough_descriptions[cough_descriptions['conceptId'].isin(related_to_clinical_finding)][
            ['conceptId', 'term']].drop_duplicates()
        for _, row in related_df.iterrows():
            print(f"Concept ID: {row['conceptId']}, Term: {row['term']}")
    else:
        print("Ни один концепт с 'cough' не связан с 'Clinical finding'.")
else:
    print("Проверка связи невозможна, так как термины с 'cough' не найдены.")