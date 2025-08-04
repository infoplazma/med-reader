from unstructured.partition.pdf import partition_pdf
import os

# Укажите путь к вашему PDF файлу
pdf_filename = "путь/к/вашему/файлу.pdf"
# Убедитесь, что файл существует
if not os.path.exists(pdf_filename):
    print(f"Ошибка: Файл не найден по пути {pdf_filename}")
else:
    try:
        # Используем partition_pdf для извлечения элементов
        elements = partition_pdf(
            filename=pdf_filename,
            # --- Стратегии извлечения (важно!) ---
            # strategy="hi_res": (Рекомендуется для точности) Использует модель детекции разметки (например, Detectron2)
            #                     для анализа структуры и может использовать OCR для изображений. Требует доп. зависимостей.
            # strategy="ocr_only": Принудительно использует OCR для всех страниц. Полезно для сканированных PDF без текстового слоя.
            # strategy="fast": Быстрый метод, извлекает встроенный текст без сложного анализа разметки. Менее точный.
            strategy="hi_res", # Попробуйте 'hi_res' для лучшего качества или 'fast' для скорости

            # --- Дополнительные параметры (примеры) ---
            infer_table_structure=True, # Пытаться распознать структуру таблиц (часто требует 'hi_res')
            model_name="yolox", # Можно указать другую модель для 'hi_res' если установлена
            languages=["rus","eng"] # Указать языки для OCR (если используется)
        )

        # Теперь 'elements' - это список. Каждый элемент - это "чанк".
        print(f"Найдено {len(elements)} элементов/чанков.")

        # Выведем первые несколько элементов (чанков)
        for i, element in enumerate(elements[:5]):
            print(f"--- Чанк {i+1} (Тип: {type(element).__name__}) ---")
            print(element.text) # Текст элемента
            # Можно посмотреть метаданные, если нужно
            # print(element.metadata.to_dict())
            print("-" * 20)

    except Exception as e:
        print(f"Произошла ошибка при обработке PDF: {e}")
        print("Возможно, вам нужно установить дополнительные зависимости:")
        print("pip install 'unstructured[local-inference]' # Для стратегии 'hi_res' с локальными моделями")
        print("Или системные пакеты: poppler-utils, tesseract-ocr")