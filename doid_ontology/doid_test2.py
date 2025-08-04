from owlready2 import get_ontology

# Загрузка DOID
do = get_ontology("http://purl.obolibrary.org/obo/doid.owl").load()

# Поиск по SNOMED CT xref
term = do.search_one(xref="SNOMEDCT_US:186720004")
if term:
    print(f"Концепт 186720004 соответствует DOID:{term.name} и является заболеванием.")
else:
    print("Концепт 186720004 не найден в DOID.")