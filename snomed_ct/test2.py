import pandas as pd

DESCRIPTIONS_FILE = r"D:\med_db\SnomedCT_ManagedServiceUS_PRODUCTION_US1000124_20250301T120000Z\Snapshot\Terminology\sct2_Description_Snapshot-en_US1000124_20250301.txt"
RELATIONSHIPS_FILE = r"D:\med_db\SnomedCT_ManagedServiceUS_PRODUCTION_US1000124_20250301T120000Z\Snapshot\Terminology\sct2_Relationship_Snapshot_US1000124_20250301.txt"

# Поиск концептов, связанных с "symptom"
descriptions_df = pd.read_csv(DESCRIPTIONS_FILE, sep='\t', dtype=str)
symptom_concepts = descriptions_df[
    (descriptions_df['term'].str.contains('symptom', case=False, na=False)) &
    # (descriptions_df['typeId'] == '900000000000003001') &
    # (descriptions_df['term'].str.strip() == "Symptom") &
    (descriptions_df['active'] == '1')
][['conceptId', 'term', 'typeId']].drop_duplicates(subset=['conceptId'])

print("Концепты с 'symptom' в названии:")
print(symptom_concepts.to_string())

# Проверка, является ли Cough (49727002) потомком
relationships_df = pd.read_csv(RELATIONSHIPS_FILE, sep='\t', dtype=str)
is_a_df = relationships_df[
    (relationships_df['active'] == '1') &
    (relationships_df['typeId'] == '116680003') &
    (relationships_df['sourceId'] == '49727002')  # Cough
][['sourceId', 'destinationId']]

print("\nРодители для Cough (49727002):")
print(is_a_df)