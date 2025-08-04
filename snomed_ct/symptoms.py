import os
import re
import pandas as pd
from core.utils import custom_print

# Пути к файлам
DIR = r"D:\med_db\SnomedCT_ManagedServiceUS_PRODUCTION_US1000124_20250301T120000Z\Snapshot\Terminology"
REL_FILE_PATH = os.path.join(DIR, "sct2_Relationship_Snapshot_US1000124_20250301.txt")
DES_FILE_PATH = os.path.join(DIR, "sct2_Description_Snapshot-en_US1000124_20250301.txt")

HAS_MANIFESTATION = "42752001"
SYNONYM = "900000000000013009"

# Загрузка данных
print("Loading relationships...")
rel = pd.read_csv(REL_FILE_PATH, sep="\t", header=None, dtype=str)
rel.columns = ["id", "effectiveTime", "active", "moduleId", "sourceId",
               "destinationId", "relationshipGroup", "typeId",
               "characteristicTypeId", "modifierId"]

print("Loading descriptions...")
desc = pd.read_csv(DES_FILE_PATH, sep="\t", header=None, dtype=str)
desc.columns = ["id", "effectiveTime", "active", "moduleId", "conceptId",
                "languageCode", "typeId", "term", "caseSignificanceId"]

# 🔍 1. Найдём все связи has manifestation
manifest_rels = rel[
    (rel["typeId"] == HAS_MANIFESTATION) &
    (rel["active"] == "1")
][["sourceId", "destinationId"]]

# 🔎 2. Получим названия заболеваний (sourceId) и симптомов (destinationId)
terms = desc[
    (desc["active"] == "1") &
    (desc["languageCode"] == "en") &
    (desc["typeId"] == SYNONYM)
][["conceptId", "term"]].drop_duplicates()

# ⛓️ 3. Соединим названия заболеваний
manifest_with_diseases = manifest_rels.merge(
    terms, left_on="sourceId", right_on="conceptId"
).rename(columns={"term": "Disease"}).drop("conceptId", axis=1)


# 🔍 4. Отфильтруем только те, где в названии есть influenza / flu
def is_real_flu(term):
    return bool(re.search(r'\b(influenza|flu)\b', term.lower()))


mask = manifest_with_diseases["Disease"].apply(is_real_flu)
# mask = manifest_with_diseases["Disease"].str.lower().str.contains("influenza|flu")
flu_related = manifest_with_diseases[mask]

# 🔁 5. Присоединим названия симптомов по destinationId
flu_symptoms = flu_related.merge(
    terms, left_on="destinationId", right_on="conceptId"
).rename(columns={"term": "Symptom"})[["Disease", "destinationId", "Symptom"]].drop_duplicates()

# 📊 Результат
custom_print("Flu-related symptoms (by term match):", flu_symptoms)
