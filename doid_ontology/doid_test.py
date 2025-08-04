import requests

# Пример: DOID для гриппа
doid = "DOID:2841"
url = f"https://raw.githubusercontent.com/DiseaseOntology/HumanDiseaseOntology/main/src/ontology/doid.obo"

response = requests.get(url)
data = response.text

# Поиск по строкам (простая реализация)
entries = data.split("[Term]")

for entry in entries:
    if f"id: {doid}" in entry:
        print(f"\n🎯 Найдено заболевание по DOID: {doid}")
        lines = entry.splitlines()
        for line in lines:
            if line.startswith("name:") or line.startswith("def:") or line.startswith("xref:") or line.startswith("synonym:"):
                print(line)
