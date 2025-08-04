import os
from chunking import PageChunkIndexer
from medical_entities_extraction import MedEntitiesExtractor, MODELS, DESCRIPTIONS_FILE, RELATIONSHIPS_FILE

MODEL = MODELS[0]
PAGES = [87, 88, 89, 90, 91, 92, 93]
ENTITIES_DIR = "entities"

BOOK_DIR = r"../data/books/en_ext"
FILES = ["Easy Paediatrics.pdf"]
INDEX_PATH = "./faiss_db/paeds_full"


if __name__ == "__main__":
    """­Headache  Позиция: 41-49 Позиция: 438-446"""
    from pprint import pprint

    indexer = PageChunkIndexer(faiss_index_path=INDEX_PATH)

    if indexer.index is None:
        print("Not found index")
        exit(1)

    extractor = MedEntitiesExtractor(MODEL, DESCRIPTIONS_FILE, RELATIONSHIPS_FILE)

    os.makedirs(ENTITIES_DIR, exist_ok=True)

    print(f"\n📄 Все чанки со страниц {PAGES}")
    for meta in indexer.filter_by_pages(PAGES):
        # Извлечение сущностей
        text = meta['text']
        print(f"page:{meta['page']}")
        print("-" * 180)
        pprint(text, width=180)
        print("-"*180)
        # Извлечение сущностей
        extracted_entities = extractor(text)
        # Вывод результатов json
        file_path = os.path.join(ENTITIES_DIR, f"page{meta['page']}.json")
        pprint(extractor.to_json(file_path), width=160)
        print("="*180)
