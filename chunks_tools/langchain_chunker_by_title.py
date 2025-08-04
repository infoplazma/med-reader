from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title
from langchain_core.documents import Document # Импортируем класс Document
import os

# --- Настройки ---
pdf_filename = "путь/к/вашему/файлу.pdf" # Укажите путь к вашему PDF файлу
strategy_to_use = "hi_res" # Стратегия для партиционирования: 'hi_res', 'fast', 'ocr_only'
# Параметры для chunk_by_title
max_chars_chunk_by_title = 2000 # Примерный макс. размер чанка после группировки
combine_under_n_chars = 250    # Объединять мелкие элементы под заголовком
new_after_n_chars = 1800       # Начинать новый чанк, если размер превышен (чуть меньше max_chars)
# ----------------

# Убедитесь, что входной файл существует
if not os.path.exists(pdf_filename):
    print(f"Ошибка: Файл не найден по пути {pdf_filename}")
else:
    try:
        # --- Шаг 1: Парсинг PDF с помощью Unstructured ---
        print(f"Шаг 1: Парсинг файла {pdf_filename} со стратегией {strategy_to_use}...")
        elements = partition_pdf(
            filename=pdf_filename,
            strategy=strategy_to_use,
            infer_table_structure=(strategy_to_use == "hi_res"),
            languages=["rus", "eng"]
        )
        print(f"Найдено {len(elements)} базовых элементов Unstructured.")

        # --- Шаг 2: Применение chunk_by_title к элементам Unstructured ---
        print(f"Шаг 2: Группировка элементов с помощью chunk_by_title...")
        # chunk_by_title принимает список Elements и возвращает новый список Elements (сгруппированных)
        chunked_elements = chunk_by_title(
            elements,
            max_characters=max_chars_chunk_by_title,
            combine_text_under_n_chars=combine_under_n_chars,
            new_after_n_chars=new_after_n_chars,
            # multipage_sections=True # Можно попробовать объединять секции между страницами
        )
        print(f"Создано {len(chunked_elements)} сгруппированных элементов/чанков.")

        # --- Шаг 3: Преобразование сгруппированных элементов в Langchain Documents ---
        print("Шаг 3: Преобразование сгруппированных элементов в объекты Langchain Document...")
        langchain_documents = []
        for chunk_element in chunked_elements:
            metadata = chunk_element.metadata.to_dict()
            # Убедимся, что имя файла есть в метаданных
            if 'filename' not in metadata:
                 metadata['filename'] = os.path.basename(pdf_filename)
            # Дополнительно можно извлечь номера страниц из элементов, составивших чанк
            page_numbers = metadata.get('page_number') # chunk_by_title часто агрегирует page_number
            if page_numbers and not isinstance(page_numbers, list): # Убедимся что это список, если нет
                 metadata['page_numbers'] = [page_numbers]
            elif page_numbers is None and hasattr(chunk_element, 'metadata_source'): # Для CompositeElement
                 pages = set()
                 if chunk_element.metadata_source and hasattr(chunk_element.metadata_source, 'page_number'):
                      pages.add(chunk_element.metadata_source.page_number)
                 metadata['page_numbers'] = sorted(list(pages)) if pages else None


            doc = Document(
                page_content=chunk_element.text,
                metadata=metadata
            )
            langchain_documents.append(doc)
        # ---------------------------------------------------------------------------

        print(f"Создано {len(langchain_documents)} объектов Langchain Document после chunk_by_title.")

        # Пример вывода информации
        print("\n--- Пример первых 2 чанков (Langchain Documents после chunk_by_title) ---")
        for i, doc in enumerate(langchain_documents[:2]):
            print(f"--- Чанк {i+1} ---")
            print(f"Текст (начало): {doc.page_content[:300]}...")
            print(f"Метаданные: {doc.metadata}")
            print("-" * 20)

        # Список 'langchain_documents' готов к использованию в Langchain

    except Exception as e:
        print(f"Произошла ошибка: {e}")
        # Добавьте обработку ошибок зависимостей