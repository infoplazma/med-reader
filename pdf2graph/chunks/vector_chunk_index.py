"""
Модуль: vector_chunk_index.py

Описание:
----------
Класс VectorChunkIndex позволяет хранить, обновлять и искать смысловые чанки markdown-документов
с векторными эмбеддингами в связке MongoDB + FAISS. Поддерживается:
    - Защита от дублирования чанков (source + anchor).
    - Массовое добавление новых чанков.
    - Семантический поиск по эмбеддингам.
    - Поиск по метаданным (например, по главам, source и т.д.).
    - Автоматическое создание уникального индекса в MongoDB.
    - Хранение сопоставления FAISS <-> Mongo ObjectID.

Использование:
--------------
1. Инициализация:
    index = VectorChunkIndex(mongo_url, db_name, collection_name, faiss_index_path, encoder_model)

2. Добавление новых чанков:
    index.add_chunks(chunks)

3. Семантический поиск:
    results = index.semantic_search("symptoms of dehydration", top_k=5)

4. Поиск по метаданным:
    docs = index.find_by_metadata({"metadata.source": "SomeBook.pdf"})

Для корректной работы необходима библиотека sentence-transformers для эмбеддингов и FAISS.

"""

import faiss
import pymongo
import numpy as np
from typing import List, Dict, Any, Tuple, Set, Optional
from sentence_transformers import SentenceTransformer
from pymongo.collection import Collection


class VectorChunkIndex:
    """
    Класс для хранения, поиска и обновления чанков с эмбеддингами.
    Использует связку MongoDB (метаданные и текст) + FAISS (векторный поиск).
    """

    def __init__(
        self,
        mongo_url: str,
        db_name: str,
        collection_name: str,
        faiss_index_path: str,
        encoder_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    ) -> None:
        """
        Инициализация соединения с MongoDB и загрузка/создание FAISS-индекса.
        Создаёт уникальный индекс в MongoDB по (anchor, metadata.source) для защиты от дублей.
        """
        # --- MongoDB ---
        self.mongo_url: str = mongo_url
        self.client: pymongo.MongoClient = pymongo.MongoClient(mongo_url)
        self.db = self.client[db_name]
        self.collection: Collection = self.db[collection_name]
        # Создаём уникальный индекс по (anchor, metadata.source) для защиты от дублей
        self.collection.create_index(
            [("anchor", pymongo.ASCENDING), ("metadata.source", pymongo.ASCENDING)],
            unique=True
        )

        # --- FAISS ---
        self.faiss_index_path: str = faiss_index_path
        self.model: SentenceTransformer = SentenceTransformer(encoder_model)
        self.dimension: int = self.model.get_sentence_embedding_dimension()
        self.index: faiss.IndexIDMap = self._load_or_create_faiss_index()
        # Сопоставление FAISS id <-> Mongo _id
        self.faiss_ids: Dict[int, str] = self._load_faiss_ids()

    def _load_or_create_faiss_index(self) -> faiss.IndexIDMap:
        """
        Загружает FAISS-индекс с диска или создаёт новый.
        """
        try:
            index = faiss.read_index(self.faiss_index_path)
            if not isinstance(index, faiss.IndexIDMap):
                index = faiss.IndexIDMap(index)
            print("FAISS index loaded.")
        except Exception:
            base_index = faiss.IndexFlatL2(self.dimension)
            index = faiss.IndexIDMap(base_index)
            print("Created new FAISS IndexIDMap with FlatL2 base.")
        return index

    def _load_faiss_ids(self) -> Dict[int, str]:
        """
        Загружает соответствие FAISS id -> Mongo ObjectID (или пустое, если база новая).
        """
        faiss_ids: Dict[int, str] = {}
        for doc in self.collection.find({}, {"faiss_id": 1, "_id": 1}):
            if "faiss_id" in doc and "_id" in doc:
                faiss_ids[int(doc["faiss_id"])] = str(doc["_id"])
        return faiss_ids

    def _get_next_faiss_id(self) -> int:
        """
        Возвращает следующий уникальный faiss_id (max+1, для flat индекса).
        """
        return max(self.faiss_ids.keys(), default=0) + 1

    def add_chunks(self, chunks: List[Dict[str, Any]]) -> None:
        """
        Добавляет только новые (не дублирующиеся) чанки в индекс.
        Дубликаты (anchor + source) автоматически фильтруются по уникальному индексу.
        """
        # --- Сбор уникальных sources ---
        sources: Set[str] = set(
            chunk.get("metadata", {}).get("source")
            for chunk in chunks if chunk.get("metadata", {}).get("source")
        )

        # --- Запрос уже существующих чанков по этим источникам ---
        existing_pairs: Set[Tuple[str, str]] = set()
        if sources:
            query = {"metadata.source": {"$in": list(sources)}}
            projection = {"anchor": 1, "metadata.source": 1}
            for doc in self.collection.find(query, projection):
                existing_pairs.add((doc.get("anchor"), doc.get("metadata", {}).get("source")))

        # --- Фильтрация новых чанков по (anchor, source) ---
        new_chunks: List[Dict[str, Any]] = [
            chunk for chunk in chunks
            if (chunk.get("anchor"), chunk.get("metadata", {}).get("source")) not in existing_pairs
        ]
        if not new_chunks:
            print("Все чанки из этих источников уже есть в базе.")
            return

        # --- Подготовка эмбеддингов для новых чанков ---
        texts: List[str] = [chunk["text"] for chunk in new_chunks]
        embeddings: np.ndarray = self.model.encode(texts, convert_to_numpy=True)

        faiss_ids: List[int] = []
        docs: List[Dict[str, Any]] = []

        # --- Назначаем faiss_id и готовим к вставке ---
        next_faiss_id: int = self._get_next_faiss_id()
        for chunk in new_chunks:
            faiss_id = next_faiss_id
            next_faiss_id += 1
            chunk["faiss_id"] = faiss_id
            docs.append(chunk)
            faiss_ids.append(faiss_id)

        # --- Вставка в Mongo ---
        inserted_ids: List[Any] = []
        if docs:
            try:
                result = self.collection.insert_many(docs, ordered=False)
                inserted_ids = result.inserted_ids
            except pymongo.errors.BulkWriteError as bwe:
                print(f"Bulk insert error (likely duplicates filtered): {bwe.details}")

        # --- FAISS: добавлять только реально вставленные чанки! ---
        if inserted_ids:
            emb_to_add: List[np.ndarray] = []
            faiss_ids_to_add: List[int] = []
            for i, _id in enumerate(inserted_ids):
                emb_to_add.append(embeddings[i])
                faiss_ids_to_add.append(faiss_ids[i])
                self.faiss_ids[faiss_ids[i]] = str(_id)
            self.index.add_with_ids(np.stack(emb_to_add), np.array(faiss_ids_to_add, dtype=np.int64))
            self.save_faiss_index()
            print(f"Добавлено новых чанков: {len(inserted_ids)}")
        else:
            print("В Mongo не было новых вставок, в FAISS ничего не добавлено.")

    def rebuild_faiss_from_mongo(self) -> None:
        """
        Перестраивает FAISS-индекс из документов в MongoDB (если файл отсутствует или повреждён).
        """
        print("Восстанавливаю FAISS-индекс из MongoDB...")
        all_docs: List[Dict[str, Any]] = list(self.collection.find({}, {"text": 1, "faiss_id": 1}))
        if not all_docs:
            print("В MongoDB нет документов для восстановления индекса.")
            return

        texts: List[str] = [doc["text"] for doc in all_docs]
        faiss_ids: List[int] = [int(doc["faiss_id"]) for doc in all_docs]
        embeddings: np.ndarray = self.model.encode(texts, convert_to_numpy=True)

        # Создать новый индекс
        base_index = faiss.IndexFlatL2(self.dimension)
        index = faiss.IndexIDMap(base_index)
        index.add_with_ids(np.stack(embeddings), np.array(faiss_ids, dtype=np.int64))
        faiss.write_index(index, self.faiss_index_path)
        print(f"FAISS-индекс восстановлен ({len(all_docs)} эмбеддингов).")

        # Перезаписать в self
        self.index = index
        self.faiss_ids = {int(doc["faiss_id"]): str(doc["_id"]) for doc in self.collection.find({}, {"faiss_id": 1, "_id": 1})}

    def save_faiss_index(self) -> None:
        """
        Сохраняет FAISS-индекс на диск.
        """
        print(f"Saving FAISS index to {self.faiss_index_path}")
        faiss.write_index(self.index, self.faiss_index_path)
        print("FAISS index saved.")

    def semantic_search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Выполняет семантический поиск по всем чанкам в базе.
        Возвращает top_k наиболее релевантных чанков (dict с text, metadata).
        """
        query_emb: np.ndarray = self.model.encode([query], convert_to_numpy=True)
        D, I = self.index.search(query_emb, top_k)
        results: List[Dict[str, Any]] = []
        for idx in I[0]:
            if idx == -1:
                continue
            idx_int = int(idx)
            mongo_id = self.faiss_ids.get(idx_int)
            doc = self.collection.find_one({"faiss_id": idx_int})
            if doc:
                results.append(doc)
        return results

    def find_by_metadata(self, metadata_query: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Поиск чанков по любым метаданным (например, {"metadata.source": "MyBook.pdf"}).
        """
        return list(self.collection.find(metadata_query))

    def update_chunk(self, anchor: str, source: str, new_data: Dict[str, Any]) -> None:
        """
        Обновляет чанк по anchor+source (или создает новый, если не найден).
        """
        self.collection.update_one(
            {"anchor": anchor, "metadata.source": source},
            {"$set": new_data},
            upsert=True
        )

    def remove_by_source(self, source: str) -> Tuple[int, Set[int]]:
        """
        Удаляет все чанки (и связанные эмбеддинги) из данного источника.
        Пересобирает FAISS-индекс, чтобы убрать эмбеддинги удалённых чанков.
        Возвращает: (количество удалённых, множество faiss_id удалённых чанков)
        """
        # 1. Найти faiss_id для удаления
        to_remove: List[Dict[str, Any]] = list(self.collection.find({"metadata.source": source}, {"faiss_id": 1}))
        faiss_ids_to_remove: Set[int] = {doc["faiss_id"] for doc in to_remove if "faiss_id" in doc}

        # 2. Удалить из MongoDB
        self.collection.delete_many({"metadata.source": source})

        # 3. Пересобрать FAISS-индекс (только по тем чанкам, что остались)
        print(f"Удалено из Mongo: {len(to_remove)}; пересобираю FAISS...")

        all_docs: List[Dict[str, Any]] = list(self.collection.find({}, {"faiss_id": 1, "text": 1}))
        faiss_ids: List[int] = []
        embeddings: List[np.ndarray] = []
        for doc in all_docs:
            if "faiss_id" in doc and "text" in doc:
                faiss_ids.append(doc["faiss_id"])
                emb = self.model.encode([doc["text"]], convert_to_numpy=True)[0]
                embeddings.append(emb)

        self.index = faiss.IndexIDMap(faiss.IndexFlatL2(self.dimension))
        if embeddings:
            self.index.add_with_ids(np.stack(embeddings), np.array(faiss_ids, dtype=np.int64))

        # Пересобрать faiss_ids mapping
        self.faiss_ids = {int(doc["faiss_id"]): str(doc["_id"]) for doc in
                          self.collection.find({}, {"faiss_id": 1, "_id": 1})}

        self.save_faiss_index()
        print("FAISS-индекс пересобран.")
        return len(to_remove), faiss_ids_to_remove


# ===== Пример использования =====
if __name__ == "__main__":
    import os
    from pprint import pprint
    from core.utils import load_json  # Предполагается, что чанки подготовлены заранее

    # === ПУТИ К ФАЙЛАМ ===
    DATA_DIR = "../data"
    # === БАЗЫ ДАННЫХ ===
    MONGO_URL = "mongodb://localhost:27017"
    DB_NAME = "mydatabase"
    COLLECTION_NAME = "chunks"
    FAISS_PATH = "chunks.index"
    CHUNKS_FILE = "chunks.json"

    faiss_path = os.path.join(DATA_DIR, FAISS_PATH)
    index = VectorChunkIndex(MONGO_URL, DB_NAME, COLLECTION_NAME, faiss_path)

    chunks_path = os.path.join(DATA_DIR, CHUNKS_FILE)
    chunks = load_json(chunks_path)
    index.add_chunks(chunks)

    # --- Восстановить FAISS-индекс из MongoDB, если он пустой ---
    if index.index.ntotal == 0:
        print("FAISS index пустой. Восстанавливаю из MongoDB...")
        index.rebuild_faiss_from_mongo()
        print("FAISS восстановлен.")

    # Поиск:
    print("\nSemantic search demo:")
    results = index.semantic_search("SPECIFIC NUTRITIONAL DEFICIENCIES", top_k=3)
    for r in results:
        print(r["header"], r.get("text", "")[:200], "\n-------------------------------------------------------\n")

    print("="*100)
    # Поиск по метаданным:
    print("\nSearch in Mongo demo:")
    # results = index.find_by_metadata({"header": "Custom contents", 'metadata.source': 'Easy Paediatrics.pdf'})
    results = index.find_by_metadata({"header": "Custom contents"})
    pprint(results, width=170)
