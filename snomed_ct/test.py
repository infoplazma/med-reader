import pandas as pd

RELATIONSHIPS_FILE = r"D:\med_db\SnomedCT_ManagedServiceUS_PRODUCTION_US1000124_20250301T120000Z\Snapshot\Terminology\sct2_Relationship_Snapshot_US1000124_20250301.txt"
DESCRIPTIONS_FILE = r"D:\med_db\SnomedCT_ManagedServiceUS_PRODUCTION_US1000124_20250301T120000Z\Snapshot\Terminology\sct2_Description_Snapshot-en_US1000124_20250301.txt"

# Проверка описания Symptom
descriptions_df = pd.read_csv(DESCRIPTIONS_FILE, sep='\t', dtype=str)
print("Описание для 418799008:")
print(descriptions_df[descriptions_df['conceptId'] == '418799008'][['conceptId', 'term', 'typeId']].to_string())

# Проверка IS_A отношений для Symptom
relationships_df = pd.read_csv(RELATIONSHIPS_FILE, sep='\t', dtype=str)
is_a_df = relationships_df[
    (relationships_df['active'] == '1') &
    (relationships_df['typeId'] == '116680003') &
    (relationships_df['destinationId'] == '418799008')
][['sourceId', 'destinationId']]

print("\nПрямые потомки Symptom (418799008):")
print(is_a_df)
print(f"Количество прямых потомков: {len(is_a_df)}")