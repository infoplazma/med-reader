import os
import json
import logging
from typing import List, Optional, Literal
from pathlib import Path

# Импорты Unstructured и Langchain
from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title
from unstructured.documents.elements import Element, CompositeElement
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from sentence_transformers import SentenceTransformer
from langchain_huggingface import HuggingFaceEmbeddings


class UnstructuredLangchainPDFProcessor:
    """
    Класс для обработки PDF-файлов с использованием Unstructured.io,
    применения стратегии чанкинга (например, chunk_by_title)
    и преобразования результатов в объекты Langchain Document.
    Включает методы для сохранения и загрузки документов.
    """

    def __init__(
            self,
            partition_strategy: str = "hi_res",
            chunking_strategy: Optional[Literal['by_title']] = 'by_title',
            # Пока поддерживаем только 'by_title' или None
            # Параметры для chunk_by_title (если используется)
            max_characters: int = 2000,
            combine_under_n_chars: int = 250,
            new_after_n_chars: int = 1800,
            # Общие параметры
            languages: List[str] = ["rus", "eng"],
            infer_table_structure: bool = True,
            embed_model: str = "michiyasunaga/BioLinkBERT-base",
            model_dir: str = "../models/biolink_chunk_model"
    ):
        """
        Инициализация процессора.

        Args:
            partition_strategy: Стратегия для unstructured.partition_pdf ('hi_res', 'fast', 'ocr_only').
            chunking_strategy: Стратегия чанкинга после партиционирования. 'by_title' или None.
            max_characters: Макс. символов для chunk_by_title.
            combine_under_n_chars: Параметр для chunk_by_title.
            new_after_n_chars: Параметр для chunk_by_title.
            languages: Языки для OCR (если используется).
            infer_table_structure: Распознавать ли структуру таблиц (рекомендуется для 'hi_res').
        """
        # Подавляем спам от pdfminer (используется внутри unstructured)
        logging.getLogger("pdfminer").setLevel(logging.WARNING)

        self.partition_strategy = partition_strategy
        self.chunking_strategy = chunking_strategy
        self.chunk_params = {
            "max_characters": max_characters,
            "combine_text_under_n_chars": combine_under_n_chars,
            "new_after_n_chars": new_after_n_chars,
        }
        self.languages = languages
        self.infer_table_structure = infer_table_structure
        self.documents: Optional[List[Document]] = None  # Здесь будут храниться обработанные документы
        self.faiss_index = None
        # self.embeddings = OpenAIEmbeddings(openai_api_key=embedding_api_key)
        # Загружаем или скачиваем модель
        if os.path.exists(model_dir):
            print(f"📂 Загружаем модель эмбединга из локальной директории: {model_dir}")
            self.embeddings = SentenceTransformer(model_dir)
        else:
            print(f"🌐 Загружаем модель с Hugging Face: {embed_model}")
            self.embeddings = SentenceTransformer(embed_model)
            self.embeddings.save(model_dir)
            print(f"💾 Модель сохранена в: {os.path.abspath(model_dir)}")

        # Оборачиваем SentenceTransformer в LangChain embeddings
        self.embeddings = HuggingFaceEmbeddings(
            model_name=model_dir,
            model_kwargs={"device": "cuda" if self.embeddings.device.type == "cuda" else "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )

        print(f"Процессор инициализирован: partition='{self.partition_strategy}', chunking='{self.chunking_strategy}'")

    def process_pdf(self, pdf_path: str) -> List[Document]:
        """
        Обрабатывает один PDF-файл: парсит, чанкует и преобразует в Langchain Documents.

        Args:
            pdf_path: Путь к PDF-файлу.

        Returns:
            Список объектов Langchain Document.

        Raises:
            FileNotFoundError: Если PDF-файл не найден.
            Exception: При ошибках парсинга или чанкинга.
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"Файл не найден: {pdf_path}")

        print(f"\n--- Обработка файла: {os.path.basename(pdf_path)} ---")
        # --- Шаг 1: Парсинг PDF ---
        print(f"[1/3] Парсинг PDF (стратегия: {self.partition_strategy})...")
        try:
            elements = partition_pdf(
                filename=pdf_path,
                strategy=self.partition_strategy,
                infer_table_structure=self.infer_table_structure and (self.partition_strategy == "hi_res"),
                languages=self.languages,
                # Можно добавить другие параметры partition_pdf при необходимости
            )
            print(f"     Найдено {len(elements)} базовых элементов.")
        except Exception as e:
            print(f"     Ошибка парсинга PDF: {e}")
            raise e  # Передаем ошибку выше

        # --- Шаг 2: Чанкинг (если стратегия выбрана) ---
        processed_elements: List[Element] = []
        if self.chunking_strategy == 'by_title':
            print(f"[2/3] Группировка элементов (стратегия: {self.chunking_strategy})...")
            try:
                processed_elements = chunk_by_title(elements, **self.chunk_params)
                print(f"     Получено {len(processed_elements)} сгруппированных элементов.")
            except Exception as e:
                print(f"     Ошибка чанкинга: {e}")
                raise e
        elif self.chunking_strategy is None:
            print("[2/3] Чанкинг пропущен (стратегия не задана).")
            processed_elements = elements  # Используем базовые элементы как чанки
        else:
            print(f"[2/3] Предупреждение: Неизвестная стратегия чанкинга '{self.chunking_strategy}'. Чанкинг пропущен.")
            processed_elements = elements

        # --- Шаг 3: Преобразование в Langchain Documents ---
        print("[3/3] Преобразование в Langchain Documents...")
        langchain_documents = []
        for element in processed_elements:
            metadata = element.metadata.to_dict()
            # Добавим имя файла, если его нет
            if 'filename' not in metadata:
                metadata['filename'] = os.path.basename(pdf_path)
            # Попробуем извлечь номера страниц (может быть числом или списком)
            page_number = metadata.get('page_number')
            if page_number is not None:
                metadata['page'] = page_number  # Langchain часто использует 'page'

            doc = Document(
                page_content=element.text,
                metadata=metadata
            )
            langchain_documents.append(doc)

        self.documents = langchain_documents  # Сохраняем результат в экземпляре класса
        print(f"     Создано {len(self.documents)} объектов Langchain Document.")
        print("--- Обработка завершена ---")
        return self.documents

    def save_to_jsonl(
            self,
            output_path: str,
            format: Literal['jsonl'] = 'jsonl'
    ):
        """
        Сохраняет обработанные Langchain Documents в файл.

        Args:
            output_path: Путь к файлу для сохранения.
            format: Формат сохранения ('jsonl').

        Raises:
            ValueError: Если документы еще не были обработаны (self.documents is None).
            NotImplementedError: Если выбран неподдерживаемый формат.
        """
        if self.documents is None:
            raise ValueError("Нет документов для сохранения. Сначала вызовите process_pdf().")

        print(f"\nСохранение {len(self.documents)} документов в {os.path.abspath(output_path)} (формат: {format})...")

        # Создает папку outputs если она отсутствует
        data_dir = Path(output_path).parent
        data_dir.mkdir(parents=True, exist_ok=True)

        if format == 'jsonl':
            try:
                with open(output_path, 'w', encoding='utf-8') as f:
                    for doc in self.documents:
                        # Создаем словарь из документа
                        doc_dict = {
                            "page_content": doc.page_content,
                            "metadata": doc.metadata
                        }
                        # Сериализуем словарь в JSON и записываем как строку
                        json_line = json.dumps(doc_dict, ensure_ascii=False)
                        f.write(json_line + '\n')
                print("     Сохранение в JSON Lines завершено.")
            except IOError as e:
                print(f"     Ошибка записи файла: {e}")
                raise e
            except Exception as e:
                print(f"     Непредвиденная ошибка при сохранении: {e}")
                raise e
        # elif format == 'json':
        #     # Реализация для сохранения в виде единого JSON массива (опционально)
        #     try:
        #         doc_list = [{"page_content": doc.page_content, "metadata": doc.metadata} for doc in self.documents]
        #         with open(output_path, 'w', encoding='utf-8') as f:
        #              json.dump(doc_list, f, ensure_ascii=False, indent=2)
        #         print("     Сохранение в JSON (массив) завершено.")
        #     except Exception as e:
        #          print(f"     Ошибка записи файла: {e}")
        #          raise e
        else:
            raise NotImplementedError(f"Формат сохранения '{format}' не поддерживается.")

    @staticmethod
    def load_from_jsonl(
            input_path: str,
            format: Literal['jsonl'] = 'jsonl'
    ) -> List[Document]:
        """
        Загружает Langchain Documents из файла.

        Args:
            input_path: Путь к файлу с документами.
            format: Формат файла ('jsonl').

        Returns:
            Список загруженных объектов Langchain Document.

        Raises:
            FileNotFoundError: Если файл не найден.
            NotImplementedError: Если выбран неподдерживаемый формат.
            json.JSONDecodeError: Если файл имеет неверный JSON формат.
            Exception: При других ошибках чтения.
        """
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Файл не найден: {input_path}")

        print(f"\nЗагрузка документов из {input_path} (формат: {format})...")
        loaded_documents = []

        if format == 'jsonl':
            try:
                with open(input_path, 'r', encoding='utf-8') as f:
                    for i, line in enumerate(f):
                        try:
                            # Убираем возможные пробельные символы в начале/конце строки
                            line = line.strip()
                            if not line:  # Пропускаем пустые строки
                                continue
                            # Десериализуем JSON из строки в словарь
                            doc_dict = json.loads(line)
                            # Создаем объект Document
                            doc = Document(
                                page_content=doc_dict.get("page_content", ""),  # Обработка отсутствия ключа
                                metadata=doc_dict.get("metadata", {})  # Обработка отсутствия ключа
                            )
                            loaded_documents.append(doc)
                        except json.JSONDecodeError as e:
                            print(f"     Ошибка декодирования JSON в строке {i + 1}: {e}")
                            print(f"     Проблемная строка: {line[:100]}...")  # Показать начало строки
                            # Можно либо пропустить строку, либо прервать загрузку
                            # continue # Пропустить эту строку
                            raise e  # Прервать загрузку при ошибке
                        except Exception as e_inner:
                            print(f"     Ошибка обработки строки {i + 1}: {e_inner}")
                            raise e_inner  # Прервать загрузку
                print(f"     Загружено {len(loaded_documents)} документов.")

            except IOError as e:
                print(f"     Ошибка чтения файла: {e}")
                raise e
            except Exception as e:
                print(f"     Непредвиденная ошибка при загрузке: {e}")
                raise e

        # elif format == 'json':
        #     # Реализация для загрузки из единого JSON массива (опционально)
        #     try:
        #         with open(input_path, 'r', encoding='utf-8') as f:
        #             doc_list = json.load(f)
        #             for doc_dict in doc_list:
        #                 doc = Document(
        #                     page_content=doc_dict.get("page_content", ""),
        #                     metadata=doc_dict.get("metadata", {})
        #                 )
        #                 loaded_documents.append(doc)
        #         print(f"     Загружено {len(loaded_documents)} документов.")
        #     except Exception as e:
        #         print(f"     Ошибка чтения/разбора JSON: {e}")
        #         raise e
        else:
            raise NotImplementedError(f"Формат загрузки '{format}' не поддерживается.")

        return loaded_documents

    def save_to_faiss(self, index_path: str):
        """Добавляет новые документы в существующий FAISS-индекс и сохраняет его."""
        if not self.documents:
            raise ValueError("Нет документов для сохранения. Выполните process_pdf сначала.")

        # Создает папку outputs если она отсутствует
        data_dir = Path(index_path).parent
        data_dir.mkdir(parents=True, exist_ok=True)

        if not os.path.exists(index_path):
            print("Индекс не найден. Создаем новый.")
            self.faiss_index = FAISS.from_documents(self.documents, self.embeddings)
        else:
            print("Загружаем существующий индекс для обновления...")
            self.faiss_index = FAISS.load_local(index_path, self.embeddings, allow_dangerous_deserialization=True)
            self.faiss_index.add_documents(self.documents)

        print("Сохраняем обновленный индекс...")
        self.faiss_index.save_local(index_path)
        print(f"Индекс успешно сохранен по пути: {os.path.abspath(index_path)}")

    def load_from_faiss(self, index_path: str):
        """Загружает FAISS-индекс с диска."""
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"Индекс FAISS не найден по пути: {index_path}")

        print(f"Загружаем индекс FAISS с пути: {index_path}")
        self.faiss_index = FAISS.load_local(index_path, self.embeddings, allow_dangerous_deserialization=True)
        print("Индекс успешно загружен.")

    def query(self, query: str, k: int = 5) -> List[Document]:
        """Ищет похожие документы в индексе FAISS на основе запроса."""
        if not self.faiss_index:
            raise ValueError("FAISS-индекс не загружен. Выполните load_from_faiss сначала.")

        print(f"Выполняем поиск по запросу: '{query}'")
        results = self.faiss_index.similarity_search(query, k=k)
        print(f"Найдено {len(results)} документов.")
        return results


# --- Пример использования ---
if __name__ == "__main__":

    # Подавляем лишний лог от pdfminer и других
    for noisy_logger in ["pdfminer", "unstructured", "PIL"]:
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)

    ARTICLE_NAMES = [
        "Management_of_Respiratory_Viral_Infection_in_Child",
        "Diagnosis_and_Management_of_Recurrent_Respiratory_",
        "Practical Approach for the Diagnosis"
                     ]
    FAISS_DB_PATH = f"./outputs/med_db.faiss"

    # 1. Инициализация процессора
    #    Используем стратегию 'fast' для примера, т.к. она не требует тяжелых зависимостей
    #    Замените на 'hi_res', если у вас установлены нужные компоненты (Detectron2/Yolox/Paddle)
    processor = UnstructuredLangchainPDFProcessor(
        partition_strategy='hi_res',  # Используем 'fast' для простоты примера
        chunking_strategy='by_title',  # Группируем по заголовкам
        max_characters=500,  # Уменьшим для наглядности чанков
        new_after_n_chars=450
    )
    for article_name in ARTICLE_NAMES:
        # Укажите путь к вашему PDF
        pdf_file_path = f"../data/articles/en/{article_name}.pdf"
        output_file_path = f"./outputs/{article_name}.jsonl"

        # --- Создание тестового PDF (если example.pdf не существует) ---
        if not os.path.exists(pdf_file_path):
            print(f"Файл {pdf_file_path} не найден. Создание простого тестового PDF...")
            exit(0)



        try:
            # 2. Обработка PDF
            documents = processor.process_pdf(pdf_file_path)

            if documents:
                # 3. Сохранение документов
                processor.save_to_jsonl(output_file_path, format='jsonl')

                # 4. Загрузка документов (для проверки)
                loaded_docs = UnstructuredLangchainPDFProcessor.load_from_jsonl(output_file_path, format='jsonl')

                # Сравнение количества (простая проверка)
                print(f"\nПроверка: Сохранено {len(documents)}, Загружено {len(loaded_docs)}")
                if loaded_docs:
                    print("\nПервый загруженный документ:")
                    print("  Текст:", loaded_docs[0].page_content[:100] + "...")
                    print("  Метаданные:", loaded_docs[0].metadata)

                processor.save_to_faiss(FAISS_DB_PATH)

        except FileNotFoundError as e:
            print(f"\nОшибка: {e}")
        except ImportError as e:
            print(f"\nОшибка импорта: {e}. Убедитесь, что все зависимости установлены.")
            print("Возможно, нужно: pip install unstructured[pdf] langchain reportlab")
        except Exception as e:
            print(f"\nПроизошла непредвиденная ошибка: {e}")
            print("Если ошибка связана с 'hi_res', убедитесь, что установлены локальные модели:")
            print("pip install 'unstructured[local-inference]' или Detectron2/Paddle")
            print("Также проверьте системные зависимости: poppler-utils, tesseract-ocr")
