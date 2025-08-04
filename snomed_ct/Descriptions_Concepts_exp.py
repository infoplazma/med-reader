import os
import pandas as pd

DIR = r"D:\med_db\SnomedCT_ManagedServiceUS_PRODUCTION_US1000124_20250301T120000Z\Snapshot\Terminology"
# Пути к файлам Snapshot
CONCEPTS_FILE = os.path.join(DIR, 'sct2_Concept_Snapshot_US1000124_20250301.txt')
DESCRIPTIONS_FILE = os.path.join(DIR, 'sct2_Description_Snapshot-en_US1000124_20250301.txt')

# Загружаем файлы (указываем разделитель табуляцию)
concepts_df = pd.read_csv(CONCEPTS_FILE, sep='\t', dtype=str)
descriptions_df = pd.read_csv(DESCRIPTIONS_FILE, sep='\t', dtype=str)

# Фильтруем только активные описания, содержащие "cough" (регистр можно учесть по желанию)
cough_descriptions = descriptions_df[
    (descriptions_df['active'] == '1') &
    (descriptions_df['term'].str.contains('cough', case=False, na=False))
]

# Получаем conceptId, которые связаны с описаниями с "cough"
cough_concept_ids = cough_descriptions['conceptId'].unique()

# Фильтруем Concepts, оставляя только активные и те, что найдены по conceptId
cough_concepts = concepts_df[
    (concepts_df['active'] == '1') &
    (concepts_df['id'].isin(cough_concept_ids))
]

# Объединяем для удобства: conceptId + description
result = cough_descriptions.merge(cough_concepts, left_on='conceptId', right_on='id')

# Показываем результат
print(result[['conceptId', 'term']])
