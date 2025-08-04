from unstructured.partition.pdf import partition_pdf
from unstructured.chunking.title import chunk_by_title
import os
from pathlib import Path

# --- Настройки ---
file_name = "Practical Approach for the Diagnosis"
# Укажите путь к вашему PDF файлу
pdf_filename = f"../data/articles/en/{file_name}.pdf"
# Имя файла для сохранения чанков
output_txt_filename = f"./outputs/{file_name}.txt"
strategy_to_use = "hi_res" # Стратегия для партиционирования
max_chars_per_chunk = 1500 # Макс. символов в чанке (примерно) для chunk_by_title
# ----------------

# Создает папку outputs если она отсутствует
data_dir = Path(output_txt_filename).parent
data_dir.mkdir(parents=True, exist_ok=True)

if not os.path.exists(pdf_filename):
     print(f"Ошибка: Файл не найден по пути {pdf_filename}")
else:
    try:
        # 1. Сначала парсим PDF на элементы
        print(f"Шаг 1: Парсинг файла {pdf_filename} со стратегией {strategy_to_use}...")
        elements = partition_pdf(
            filename=pdf_filename,
            strategy=strategy_to_use,
            infer_table_structure=(strategy_to_use == "hi_res"),
            languages=["rus", "eng"]
            )
        print(f"Найдено {len(elements)} базовых элементов.")

        # 2. Затем применяем чанкинг по заголовкам к этим элементам
        print(f"Шаг 2: Группировка элементов в чанки по заголовкам (max_chars ~{max_chars_per_chunk})...")
        chunks = chunk_by_title(
            elements,
            max_characters=max_chars_per_chunk,
            combine_text_under_n_chars=200, # Объединять мелкие текстовые блоки
            new_after_n_chars=max_chars_per_chunk # Начинать новый чанк, если текущий превышает лимит
        )
        print(f"Создано {len(chunks)} сгруппированных чанков.")

        # --- Сохранение сгруппированных чанков в файл ---
        print(f"Сохранение сгруппированных чанков в файл: {output_txt_filename}")
        with open(output_txt_filename, "w", encoding="utf-8") as f_out:
             for i, chunk in enumerate(chunks):
                 # Записываем разделитель и номер чанка
                 # Тип чанка здесь обычно CompositeElement или Table, если таблица не объединилась
                 f_out.write(f"--- Сгруппированный Чанк {i+1} (Тип: {type(chunk).__name__}) ---\n")
                 # Записываем текст чанка
                 f_out.write(chunk.text)
                 # Добавляем две новые строки для разделения
                 f_out.write("\n\n")

        print("Сохранение сгруппированных чанков завершено.")
        # ----------------------------------------------

        # Опционально: Выведем первые несколько чанков для проверки
        print("\nПервые 2 сгруппированных чанка (для проверки):")
        for i, chunk in enumerate(chunks[:2]):
             print(f"--- Сгруппированный Чанк {i+1} (Тип: {type(chunk).__name__}) ---")
             print(chunk.text[:300] + "..." if len(chunk.text) > 300 else chunk.text) # Показать начало текста
             print("-" * 20)


    except Exception as e:
        print(f"Произошла ошибка: {e}")
        if 'partition_pdf' in str(e) or 'hi_res' in str(e):
             print("Возможно, вам нужно установить дополнительные зависимости:")
             if strategy_to_use == "hi_res":
                  print("Для 'hi_res': pip install 'unstructured[local-inference]' или 'unstructured[detectron2]'/'unstructured[paddlepaddle]'")
             print("Также могут требоваться системные пакеты: poppler-utils, tesseract-ocr")