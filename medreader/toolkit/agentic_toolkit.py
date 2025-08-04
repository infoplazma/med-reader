"""
agentic_toolkit.py

Многофункциональный класс AgenticToolkit — ядро инструментов для Agentic Workflow на базе структурированных чанков:
- MongoDB + FAISS (или другая векторная БД через index-объект)
- Гибридный и иерархический поиск, сжатие, расширение, аннотирование, визуализация, аудит, экспорт/импорт,
- Дупликат-чек, семантический поиск, теггинг, версионирование, orchestration (агентные паттерны)

Все методы названы по паттерну: retrieve, compress, link, audit, annotate, history, visualize, export, import, deduplicate, merge, split, orchestrate и др.
Подходит для RAG-сценариев, проектирования multi-agent LLM систем и продвинутого knowledge management.

Требует готового индекса типа VectorChunkIndex (или совместимого класса), который реализует методы semantic_search, find_by_metadata и т.д.
"""

from typing import List, Dict, Optional, Any, Callable, Set, Tuple
import networkx as nx
import hashlib
import json
import tiktoken

Chunk = Dict[str, Any]
Chunks = List[Chunk]
Metadata = Dict[str, Any]


class AgenticToolkit:
    """
    Класс инструментов для Agentic Workflow (RAG, multi-agent LLM, knowledge management).
    Использует VectorChunkIndex (или его аналог) для доступа к базе знаний и эмбеддингам.
    """

    def __init__(self, index: Any):
        """
        :param index: Экземпляр VectorChunkIndex или совместимого класса (см. vector_chunk_index.py).
        """
        self.index = index

    # 1. Гибридный/иерархический поисковик
    def retrieve_chunks(
        self,
        query: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        top_k: int = 5
    ) -> Chunks:
        """
        Гибридный поиск: semantic (через FAISS) и/или по метаданным (через Mongo).
        :param query: Текстовый запрос (semantic search).
        :param metadata: Словарь метаданных для фильтрации (например, {"metadata.source": "book.pdf"}).
        :param top_k: Количество возвращаемых чанков.
        :return: Список уникальных чанков.
        """
        results: List[Chunk] = []
        if query:
            results.extend(self.index.semantic_search(query, top_k=top_k))
        if metadata:
            meta_chunks = self.index.find_by_metadata(metadata)
            results.extend(meta_chunks)
        # dedup по anchor+source
        seen: Set[Tuple[Optional[str], Optional[str]]] = set()
        unique_results: List[Chunk] = []
        for ch in results:
            k = (ch.get("anchor"), ch.get("metadata", {}).get("source"))
            if k not in seen:
                seen.add(k)
                unique_results.append(ch)
        return unique_results[:top_k]

    # 2. Сжатие (summary)
    def get_chunk_by_id(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        """
        Возвращает чанк по его id (строка или ObjectId).
        """
        # Обычно id в Mongo — это ObjectId, но если он сериализован как строка, тоже ищем.
        collection = getattr(self.index, "collection", None)
        if collection is None:
            raise RuntimeError("VectorChunkIndex не содержит Mongo-коллекцию!")
        # Если chunk_id это строка, пытаемся привести к ObjectId
        try:
            from bson import ObjectId
            obj_id = ObjectId(chunk_id)
        except Exception:
            obj_id = chunk_id
        doc = collection.find_one({"_id": obj_id}) or collection.find_one({"_id": chunk_id})
        return doc

    # 3. Сжатие (summary)
    def compress_chunks(self, chunks: Chunks, summary_fn: Callable[[str], str]) -> Chunk:
        """
        Агрегирует тексты чанков, строит summary, сохраняет anchors и метаданные.
        :param chunks: Список чанков для сжатия.
        :param summary_fn: Функция-резюмирующая (например, LLM или простая заглушка).
        :return: Новый чанк с summary.
        """
        texts = [ch.get("text", "") for ch in chunks]
        summary = summary_fn("\n\n".join(texts))
        new_chunk = {
            "text": summary,
            "header": "Summary",
            "anchors": [ch.get("anchor") for ch in chunks],
            "metadata": {
                "original_anchors": [ch.get("anchor") for ch in chunks],
                "sources": list({ch.get("metadata", {}).get("source") for ch in chunks}),
                "compression": "summary"
            }
        }
        return new_chunk

    # 4. Строим граф связей по path/anchor
    def link_chunks(self, chunks: Chunks) -> nx.DiGraph:
        """
        Строит граф по path или anchor для визуализации или анализа связей.
        :param chunks: Список чанков.
        :return: Направленный граф NetworkX.
        """
        G = nx.DiGraph()
        for ch in chunks:
            path = ch.get("path", [])
            for i in range(1, len(path)):
                parent = " > ".join(path[:i])
                child = " > ".join(path[:i + 1])
                G.add_edge(parent, child)
        return G

    # 5. История изменений (audit)
    def audit_chunk(self, chunk: Chunk, agent_id: str) -> None:
        """
        Добавляет запись в историю изменений (metadata.history) для chunk-а.
        :param chunk: Изменяемый чанк (dict).
        :param agent_id: Строка — идентификатор агента/пользователя.
        """
        from datetime import datetime
        md = chunk.setdefault("metadata", {})
        md.setdefault("history", []).append({
            "agent": agent_id,
            "timestamp": datetime.utcnow().isoformat()
        })

    # 6. Теггинг и аннотации
    def annotate_chunk(self, chunk: Chunk, tags: List[str], notes: str = "") -> None:
        """
        Добавляет теги и опциональные заметки (metadata).
        """
        md = chunk.setdefault("metadata", {})
        md.setdefault("tags", []).extend(tags)
        if notes:
            md.setdefault("notes", []).append(notes)

    # 7. История использования (usage logger)
    def get_chunk_history(self, chunk: Chunk) -> List[Dict]:
        """
        Возвращает историю (metadata.history) одного чанка.
        """
        return chunk.get("metadata", {}).get("history", [])

    # 8. Визуализация графа связей (networkx + matplotlib)
    def visualize_chunks(self, chunks: Chunks) -> None:
        """
        Визуализирует структуру чанков в виде графа (через networkx).
        """
        import matplotlib.pyplot as plt
        G = self.link_chunks(chunks)
        nx.draw(G, with_labels=True, font_size=8)
        plt.show()

    # 9. Экспорт чанков в JSON (ObjectId в str)
    def export_chunks(self, path: str, chunks: Optional[Chunks] = None) -> None:
        """
        Экспортирует чанки в JSON-файл, сериализуя ObjectId и другие специальные типы.
        :param path: Путь к файлу.
        :param chunks: Список чанков (если не указан — экспорт всей коллекции).
        """
        import copy
        try:
            from bson import ObjectId
        except ImportError:
            ObjectId = None  # если bson не установлен — игнорируем

        def fix_obj(obj):
            if isinstance(obj, dict):
                return {k: fix_obj(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [fix_obj(v) for v in obj]
            elif ObjectId is not None and isinstance(obj, ObjectId):
                return str(obj)
            return obj

        collection = getattr(self.index, "collection", None)
        if chunks is None and collection:
            to_export = list(collection.find())
        elif chunks is not None:
            to_export = chunks
        else:
            raise RuntimeError("Nothing to export (no collection and no chunks)")
        to_export = [fix_obj(copy.deepcopy(ch)) for ch in to_export]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(to_export, f, ensure_ascii=False, indent=2)

    # 10. Импорт чанков из файла
    def import_chunks(self, path: str) -> Chunks:
        """
        Импортирует чанки из JSON-файла.
        :param path: Путь к файлу.
        :return: Список чанков.
        """
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    # 11. Сборка промпта для LLM (c учётом ограничения на длину)
    def count_tokens(self, text: str, model: str = "gpt-4o") -> int:
        enc = tiktoken.encoding_for_model(model)
        return len(enc.encode(text))

    def build_llm_prompt(self, chunks, model="gpt-4o", max_tokens=13000):
        enc = tiktoken.encoding_for_model(model)
        out = []
        tokens = 0
        for ch in chunks:
            text = ch.get("text", "")
            chunk_tokens = len(enc.encode(text))
            if tokens + chunk_tokens > max_tokens:
                break
            out.append(text)
            tokens += chunk_tokens
        return "\n\n".join(out)

    # 12. Dedup (по anchor+source)
    def deduplicate_chunks(self, chunks: Chunks) -> Chunks:
        """
        Убирает дубликаты по anchor+source.
        """
        seen: Set[Tuple[Optional[str], Optional[str]]] = set()
        unique_chunks: List[Chunk] = []
        for ch in chunks:
            k = (ch.get("anchor"), ch.get("metadata", {}).get("source"))
            if k not in seen:
                seen.add(k)
                unique_chunks.append(ch)
        return unique_chunks

    # 13. Слияние чанков (merge для передачи в LLM)
    def merge_chunks(self, chunks: Chunks) -> Chunk:
        """
        Объединяет несколько чанков в один.
        """
        text = "\n\n".join(ch.get("text", "") for ch in chunks)
        merged = dict(chunks[0]) if chunks else {}
        merged["text"] = text
        return merged

    # 14. Разделение чанка на подчанки по длине
    def split_chunk(self, chunk: Chunk, max_length: int = 1000) -> Chunks:
        """
        Разбивает один чанк на несколько, если он превышает max_length.
        """
        text = chunk.get("text", "")
        parts = [text[i:i + max_length] for i in range(0, len(text), max_length)]
        out: Chunks = []
        for part in parts:
            new_chunk = dict(chunk)
            new_chunk["text"] = part
            out.append(new_chunk)
        return out

    # 15. Получение всех custom-contents (headers) для источников
    def get_all_sources_metadata(self, metadata: Dict[str, Any] = {"header": "Custom contents"}) -> List[Dict[str, Any]]:
        """
        Возвращает список всех источников с их custom contents (например, список заголовков книги).
        :param metadata: Запрос к метаданным (по умолчанию все custom contents).
        :return: Список документов с headers для каждого источника.

        Пример источника из списка:
        {'_id': ObjectId('686d24a8532153c68b6d26ce'),
          'anchor': 'custom-contents',
          'faiss_id': 181,
          'header': 'Custom contents',
          'level': 0,
          'metadata': {'anchor': 'custom-contents',
                       'header': 'Custom contents',
                       'length_chars': 13191,
                       'length_tokens': 1266,
                       'length_words': 974,
                       'level': 0,
                       'path': ['Custom contents'],
                       'source': 'Easy Paediatrics.pdf'},
          'path': ['Custom contents'],
          'text': '# Custom contents:\n'
                  '- [Contents](#contents)\n'
                  '- [Contributors](#contributors)\n'
                  ...
        """
        return self.index.find_by_metadata(metadata)

    # 16. Словарь источник → custom-contents (headers)
    def get_sources_with_headers_text(self) -> Dict[str, str]:
        """
        Возвращает dict: {source_name: headers_text} для всех источников, где есть Custom contents.
        """
        return {source['metadata']['source']: source['text'] for source in self.get_all_sources_metadata()}

    # 17. Список источников с custom-contents
    def get_source_list(self) -> List[str]:
        """
        Возвращает список названий источников (книг, файлов и т.п.).
        """
        return list(self.get_sources_with_headers_text())

    # 18. Получить custom contents для конкретного источника
    def get_headers_text(self, source: str) -> Optional[str]:
        """
        Получить текст Custom contents для источника (книги).
        :param source: Имя источника (например, PDF файл).
        :return: Строка с markdown оглавлением или None.
        """
        res = self.get_sources_with_headers_text()
        return res.get(source)

    # 19. Оркестрация: собрать релевантный контекст по вопросу (в перспективе — более сложная логика)
    def orchestrate_retrieval(
        self,
        question: str,
        strategy: str = "hybrid",
        context_tokens: int = 4000
    ) -> List[Chunk]:
        """
        Высокоуровневая функция: подобрать топовые чанки для вопроса (семантика+структура).
        Можно доработать под цепочки агентов.
        """
        # Пока просто semantic + top_k
        chunks = self.retrieve_chunks(query=question, top_k=10)
        return chunks

    # 20. Поиск релевантных headers (stub, требует реализации)
    def find_relevant_headers(self, question: str, headers: List[str]) -> List[str]:
        """
        Находит релевантные заголовки (темы) для поиска ответа на вопрос.
        Можно реализовать через sentence-transformer, LLM или правила.
        :param question: Вопрос пользователя.
        :param headers: Список заголовков.
        :return: Отфильтрованный и отсортированный список релевантных заголовков.
        """
        # Заглушка — реализация через LLM или эмбеддинги
        raise NotImplementedError("Функция не реализована: используйте sentence-transformer или LLM.")

    # --- Хелперы ---
    @staticmethod
    def hash_chunk(chunk: Chunk) -> str:
        """
        Генерирует MD5-хэш по тексту и anchor (можно использовать для deduplication, версионирования и т.д.).
        """
        data = chunk.get("text", "") + (chunk.get("anchor", "") or "")
        return hashlib.md5(data.encode("utf-8")).hexdigest()
