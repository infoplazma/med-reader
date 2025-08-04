from typing import List, Dict, Any, Tuple
from unstructured.partition.pdf import partition_pdf
from sentence_transformers import SentenceTransformer
from sklearn.cluster import DBSCAN
import numpy as np
import json
import os
import logging
import re


class PDFChunkExtractor:
    """
    Класс для извлечения чанков из PDF-файлов с выделением ссылок на литературу.
    Использует гибридный подход: layout-aware разбиение (unstructured) и семантическую
    фильтрацию (embeddings + DBSCAN) для отделения основного контента от ссылок.
    """

    def __init__(
            self,
            pdf_path: str,
            embedding_model: str = "michiyasunaga/BioLinkBERT-base",
            eps: float = 0.5,
            min_samples: int = 2
    ) -> None:
        """Инициализация класса."""
        logging.basicConfig(filename="chunk_extractor.log", level=logging.INFO,
                            format="%(asctime)s - %(message)s")
        logging.info("Инициализация PDFChunkExtractor...")
        print("Инициализация PDFChunkExtractor...")

        self.pdf_path: str = pdf_path
        self.embedding_model: SentenceTransformer = SentenceTransformer(embedding_model)
        self.eps: float = eps
        self.min_samples: int = min_samples
        self.content_chunks: List[Dict[str, str]] = []
        self.references: List[Dict[str, str]] = []

    def _check_file_exists(self) -> None:
        """Проверка существования PDF-файла."""
        msg = f"Проверка файла: {self.pdf_path}"
        logging.info(msg)
        print(msg)
        if not os.path.exists(self.pdf_path):
            raise FileNotFoundError(f"Файл {self.pdf_path} не найден в текущей директории.")

    def _partition_pdf(self) -> List[Any]:
        """Разбиение PDF на элементы с использованием unstructured."""
        msg = "Начинаем разбиение PDF..."
        logging.info(msg)
        print(msg)
        try:
            elements = partition_pdf(
                filename=self.pdf_path,
                strategy="hi_res",
                infer_table_structure=True,
                extract_images_in_pdf=False,
            )
            msg = f"Извлечено {len(elements)} элементов из PDF."
            logging.info(msg)
            print(msg)
            return elements
        except Exception as e:
            error_msg = str(e).lower()
            if "poppler" in error_msg:
                raise Exception(
                    "Ошибка: Poppler не установлен или не добавлен в PATH. "
                    "Установите Poppler: https://github.com/oschwartz10612/poppler-windows/releases"
                )
            elif "tesseract" in error_msg:
                raise Exception(
                    "Ошибка: Tesseract OCR не установлен или не добавлен в PATH. "
                    "Установите Tesseract: https://github.com/UB-Mannheim/tesseract/wiki"
                )
            raise Exception(f"Ошибка при обработке PDF: {str(e)}")

    def _split_by_layout(self, elements: List[Any]) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
        """Разделение чанков на содержательные и ссылки на основе структуры документа."""
        msg = "Разделение чанков по структуре..."
        logging.info(msg)
        print(msg)
        references_section: bool = False
        content_chunks: List[Dict[str, str]] = []
        references: List[Dict[str, str]] = []

        for i, el in enumerate(elements):
            if el.text and len(el.text.strip()) > 10:
                # Точное обнаружение заголовка "References"
                if el.category in ["Title", "SectionHeader"] and "References" == el.text.strip():
                    references_section = True
                    msg = f"Найден раздел References: {el.text}"
                    logging.info(msg)
                    print(msg)
                # Резервное условие: последние 20% элементов, если это ListItem с номером ссылки
                elif not references_section and i > len(elements) * 0.8 and el.category == "ListItem" and re.match(
                        r"^\[\d+\]", el.text.strip()):
                    references_section = True
                    msg = f"Предполагаемый раздел References (по позиции и типу): {el.text}"
                    logging.info(msg)
                    print(msg)
                elif references_section:
                    references.append({"type": el.category, "text": el.text.strip()})
                else:
                    if el.category != "Image":
                        content_chunks.append({"type": el.category, "text": el.text.strip()})

        msg = f"Содержательных чанков: {len(content_chunks)}, ссылок: {len(references)}"
        logging.info(msg)
        print(msg)
        return content_chunks, references

    def _filter_inline_references(
            self, chunks: List[Dict[str, str]]
    ) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
        """Фильтрация встроенных ссылок с использованием BioLinkBERT и DBSCAN."""
        msg = "Фильтрация встроенных ссылок с использованием BioLinkBERT..."
        logging.info(msg)
        print(msg)
        texts: List[str] = [chunk["text"] for chunk in chunks]
        if not texts:
            msg = "Нет текстов для фильтрации."
            logging.info(msg)
            print(msg)
            return chunks, []

        embeddings: np.ndarray = self.embedding_model.encode(texts, convert_to_tensor=False)
        clustering = DBSCAN(eps=self.eps, min_samples=self.min_samples, metric="cosine").fit(embeddings)
        labels: np.ndarray = clustering.labels_

        final_content: List[Dict[str, str]] = []
        inline_references: List[Dict[str, str]] = []

        for chunk, label in zip(chunks, labels):
            # Явные признаки ссылки: начинается с [число] или содержит doi:
            is_reference = (
                    chunk["type"] == "ListItem" and re.match(r"^\[\d+\]", chunk["text"].strip()) or
                    "doi:" in chunk["text"].lower()
            )
            if label == -1 or not is_reference:
                final_content.append(chunk)
            else:
                inline_references.append(chunk)

        msg = f"После фильтрации: содержательных чанков {len(final_content)}, встроенных ссылок {len(inline_references)}"
        logging.info(msg)
        print(msg)
        return final_content, inline_references

    def _merge_short_chunks(self, chunks: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """Объединение коротких чанков с предыдущими или последующими."""
        merged_chunks = []
        prev_chunk = None

        for chunk in chunks:
            if prev_chunk and len(chunk["text"].strip()) < 20 and chunk["type"] in ["Title", "NarrativeText"]:
                prev_chunk["text"] += " " + chunk["text"]
            else:
                if prev_chunk:
                    merged_chunks.append(prev_chunk)
                prev_chunk = chunk.copy()

        if prev_chunk:
            merged_chunks.append(prev_chunk)

        return merged_chunks

    def extract_chunks(self) -> Dict[str, List[Dict[str, str]]]:
        """Основной метод для извлечения чанков и ссылок."""
        msg = "Запуск извлечения чанков..."
        logging.info(msg)
        print(msg)
        self._check_file_exists()
        elements: List[Any] = self._partition_pdf()
        content_chunks, references = self._split_by_layout(elements)
        final_content_chunks, inline_references = self._filter_inline_references(content_chunks)
        self.content_chunks = self._merge_short_chunks(final_content_chunks)
        self.references = references + inline_references

        msg = "Извлечение завершено."
        logging.info(msg)
        print(msg)
        return {
            "content": self.content_chunks,
            "references": self.references
        }

    def save_to_json(self, output_file: str) -> None:
        """Сохранение результата в JSON-файл."""
        msg = f"Сохранение в файл: {output_file}"
        logging.info(msg)
        print(msg)
        result: Dict[str, List[Dict[str, str]]] = {
            "content": self.content_chunks,
            "references": self.references
        }
        try:
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
            msg = f"Результат успешно сохранён в файл: {output_file}"
            logging.info(msg)
            print(msg)
        except Exception as e:
            msg = f"Ошибка при сохранении файла: {str(e)}"
            logging.error(msg)
            print(msg)

    def print_summary(self) -> None:
        """Вывод краткой статистики и примеров."""
        msg = "Вывод сводки результатов:"
        logging.info(msg)
        print(msg)
        print(f"✅ Извлечено {len(self.content_chunks)} содержательных чанков.")
        print(f"Найдено {len(self.references)} ссылок (включая встроенные).")

        print("\nПример первых 5 содержательных чанков:")
        for i, chunk in enumerate(self.content_chunks[:5]):
            print(f"Чанк {i + 1} [{chunk['type']}]: {chunk['text'][:100]}...")

        print("\nПример первых 5 ссылок:")
        for i, ref in enumerate(self.references[:5]):
            print(f"Ссылка {i + 1} [{ref['type']}]: {ref['text'][:100]}...")


if __name__ == "__main__":
    ARTICLE_PATH = "../data/articles/en/Management_of_Respiratory_Viral_Infection_in_Child.pdf"
    ARTICLE_PATH = "../data/articles/en/Diagnosis_and_Management_of_Recurrent_Respiratory_.pdf"

    print("Запуск программы...")
    extractor = PDFChunkExtractor(
        pdf_path=ARTICLE_PATH,
        embedding_model="michiyasunaga/BioLinkBERT-base",
        eps=0.5,
        min_samples=2
    )
    chunks = extractor.extract_chunks()
    extractor.save_to_json("hybrid_chunks_from_management_respiratory.json")
    extractor.print_summary()
    print("Программа завершена.")
