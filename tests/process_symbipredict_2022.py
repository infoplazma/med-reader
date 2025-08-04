import pandas as pd
import json
from collections import defaultdict

# 🔹 Загрузка CSV-файла
file_path = "SymbiPredict/symbipredict_2022.csv"  # ← путь к твоему файлу
df = pd.read_csv(file_path)

# 🔹 Отделяем названия симптомов
symptom_cols = df.columns.drop("prognosis")

# 🔹 Структура: {disease: {symptoms: {symptom: frequency}}}
disease_symptoms = defaultdict(lambda: {"symptoms": {}})

# 🔹 Обход по диагнозам
for disease, group in df.groupby("prognosis"):
    total_cases = len(group)
    symptom_sums = group[symptom_cols].sum()

    for symptom in symptom_cols:
        freq = round(symptom_sums[symptom] / total_cases, 3)
        if freq > 0:
            disease_symptoms[disease]["symptoms"][symptom] = freq

# 🔹 Сохраняем как JSON
output_path = "SymbiPredict/disease_symptom_frequencies.json"
with open(output_path, "w") as f:
    json.dump(disease_symptoms, f, indent=2)

print(f"✅ JSON сохранён: {output_path}")
