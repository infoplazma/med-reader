import os
import re
import logging
# import warnings
import fitz  # PyMuPDF
import pytesseract
from pdf2docx import Converter
from pdfplumber import open as pdfplumber_open
from PIL import Image
import tempfile
import subprocess
from tqdm import tqdm
from typing import List, Optional
from translators.russian_to_english_translator import MedicalTranslator

# === Логгирование ===
logger = logging.getLogger("PDFPreprocessor")
logger.setLevel(logging.INFO)
logger.propagate = False  # 🔒 Предотвращаем дублирование логов

if not logger.handlers:
    console_handler = logging.StreamHandler()
    formatter = logging.Formatter("📌 %(asctime)s — %(levelname)s — %(message)s", datefmt="%H:%M:%S")
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

# 🔇 Отключаем CropBox предупреждения от pdfminer
# warnings.filterwarnings("ignore", message="CropBox missing from /Page")
logging.getLogger("pdfplumber").setLevel(logging.ERROR)
logging.getLogger("pdfminer").setLevel(logging.ERROR)


class PDFPreprocessor:
    """
    Класс для предварительной обработки PDF-документов, включая:
    - проверку наличия текстового слоя
    - OCR-извлечение текста
    - конвертацию в .docx/.txt
    - постраничное и логическое разбиение текста
    - машинный перевод с использованием MarianMT
    """

    def __init__(self, filepath: str, lang: str = "rus", models_dir: str = "../models") -> None:
        self.filepath: str = filepath
        self.lang: str = lang
        translator_path: str = os.path.join(models_dir, "translator_ru_en" if lang == "rus" else "translator_en_ru")
        self.translator: MedicalTranslator = MedicalTranslator(local_dir=translator_path)
        logger.info(f"Инициализация завершена. Язык OCR: {self.lang}")

    def has_text_layer(self) -> bool:
        """Проверяет, содержит ли PDF текстовый слой."""
        logger.info("Проверка на наличие текстового слоя...")
        doc = fitz.open(self.filepath)
        has_text = any(page.get_text().strip() for page in doc)
        logger.info(f"Текстовый слой {'обнаружен' if has_text else 'отсутствует'}.")
        return has_text

    def ocr_to_text(self) -> List[str]:
        """Выполняет OCR постранично и возвращает список страниц с текстом."""
        logger.info("Запуск OCR-обработки...")
        doc = fitz.open(self.filepath)
        pages_text: List[str] = []
        for page in tqdm(doc, desc="OCR страниц"):
            pix = page.get_pixmap(dpi=300)
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as img_temp:
                img_temp.write(pix.tobytes("png"))
                img_temp_path: str = img_temp.name
            img = Image.open(img_temp_path)
            page_text: str = pytesseract.image_to_string(img, lang=self.lang)
            pages_text.append(page_text)
            os.remove(img_temp_path)
        logger.info("OCR завершён успешно.")
        return pages_text

    def convert_to_docx(self, output_path: str = "output.docx") -> str:
        """Конвертирует PDF в DOCX."""
        logger.info(f"Конвертация PDF → DOCX: {output_path}")
        cv = Converter(self.filepath)
        cv.convert(output_path)
        cv.close()
        logger.info("DOCX конвертация завершена.")
        return output_path

    def convert_to_txt(self, output_path: str = "output.txt") -> str:
        """Конвертирует PDF в текст через pandoc."""
        logger.info(f"Конвертация PDF → TXT: {output_path}")
        command = ["pandoc", self.filepath, "-o", output_path]
        result = subprocess.run(command, capture_output=True)
        if result.returncode == 0:
            logger.info("TXT конвертация завершена.")
            return output_path
        else:
            logger.error("Ошибка при конвертации через pandoc.")
            raise RuntimeError("Ошибка при конвертации через pandoc")

    def read_with_pdfplumber(self, use_ocr: bool = False) -> List[str]:
        """Читает PDF постранично с использованием pdfplumber. Если use_ocr=True — использует OCR при пустой странице."""
        logger.info(f"Чтение PDF с помощью pdfplumber (OCR={'да' if use_ocr else 'нет'})...")
        pages_text: List[str] = []
        with pdfplumber_open(self.filepath) as pdf:
            for page in tqdm(pdf.pages, desc="Чтение страниц"):
                text: Optional[str] = page.extract_text()
                if not text and use_ocr:
                    img = page.to_image(resolution=300).original
                    text = pytesseract.image_to_string(img, lang=self.lang)
                pages_text.append(text or "")
        logger.info("Чтение PDF завершено успешно.")
        return pages_text

    @staticmethod
    def split_text_into_chunks(text: str, max_chars: int = 400) -> List[str]:
        """Разбивает текст на чанки по предложению не превышающие max_chars символов."""
        sentences: List[str] = re.split(r'(?<=[.!?])\s+', text)
        chunks: List[str] = []
        current_chunk: str = ""
        for sentence in sentences:
            if len(current_chunk) + len(sentence) + 1 <= max_chars:
                current_chunk += f" {sentence}"
            else:
                chunks.append(current_chunk.strip())
                current_chunk = sentence
        if current_chunk:
            chunks.append(current_chunk.strip())
        return chunks

    def translate_text_by_page(self, page_text: str, max_chars: int = 400) -> str:
        """Переводит одну страницу текста, разбитую на чанки."""
        if not page_text.strip():
            logger.warning("Пустая страница, пропускаем перевод.")
            return ""
        chunks: List[str] = self.split_text_into_chunks(page_text, max_chars)
        translated_chunks: List[str] = [self.translator.translate(chunk) for chunk in chunks]
        return ' '.join(translated_chunks)

    def translate_text(self, pages_text: List[str], max_chars: int = 400) -> str:
        """Переводит список страниц и объединяет в итоговый текст."""
        translated_pages: List[str] = []
        for i, page_text in enumerate(tqdm(pages_text, desc="Перевод страниц")):
            translated_page: str = self.translate_text_by_page(page_text, max_chars)
            translated_pages.append(f"\n\n=== Page {i + 1} ===\n{translated_page}")
        return "\n".join(translated_pages)

    @staticmethod
    def split_text_into_paragraphs(text: str) -> List[str]:
        """Разбивает текст на абзацы по пустым строкам."""
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        logger.info(f"Текст разбит на {len(paragraphs)} абзацев.")
        return paragraphs

    @staticmethod
    def split_text_into_logical_blocks(text: str) -> List[str]:
        """Разбивает текст на логические блоки по заголовкам и паттернам."""
        block_pattern = re.compile(r'(?:^\d+\.\s.+|\n[А-ЯA-Z].+:)', re.MULTILINE)
        matches = list(block_pattern.finditer(text))
        if not matches:
            logger.warning("Логические блоки не найдены, возвращаем весь текст одним блоком.")
            return [text.strip()]
        blocks = []
        start = 0
        for match in matches:
            end = match.start()
            if start != end:
                blocks.append(text[start:end].strip())
            start = end
        blocks.append(text[start:].strip())
        logger.info(f"Текст разбит на {len(blocks)} логических блоков.")
        return blocks

    def translate_paragraphs(self, text: str, max_chars: int = 400) -> str:
        """Переводит текст, разбивая его на абзацы."""
        paragraphs = self.split_text_into_paragraphs(text)
        translated_paragraphs = []
        for para in tqdm(paragraphs, desc="Перевод абзацев"):
            chunks = self.split_text_into_chunks(para, max_chars)
            translated_chunks = [self.translator.translate(chunk) for chunk in chunks]
            translated_paragraphs.append(' '.join(translated_chunks))
        return '\n\n'.join(translated_paragraphs)

    def translate_logical_blocks(self, text: str, max_chars: int = 400) -> str:
        """Переводит текст по логическим блокам (разделы, заголовки)."""
        blocks = self.split_text_into_logical_blocks(text)
        translated_blocks = []
        for block in tqdm(blocks, desc="Перевод логических блоков"):
            chunks = self.split_text_into_chunks(block, max_chars)
            translated_chunks = [self.translator.translate(chunk) for chunk in chunks]
            translated_blocks.append(' '.join(translated_chunks))
        return '\n\n'.join(translated_blocks)

    def save_translated(self, content: str, filename: str) -> None:
        """Сохраняет переведённый текст и выводит абсолютный путь."""
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        with open(filename, "w", encoding="utf-8") as f:
            f.write(content)
        abs_path = os.path.abspath(filename)
        logger.info(f"✅ Перевод сохранён: {abs_path}")


# === Пример использования ===
if __name__ == "__main__":
    FILE_PATH = "../data/articles/ru/Viral, bacterial respiratory.pdf"
    pdf = PDFPreprocessor(FILE_PATH, lang="rus")

    # Определим способ извлечения
    if pdf.has_text_layer():
        pages = pdf.read_with_pdfplumber()
    else:
        pages = pdf.ocr_to_text()

    # Перевод
    translated_all = pdf.translate_text(pages)
    pdf.save_translated(translated_all, "output/translated_text_full.txt")

    merged_text = "\n".join(pages)
    translated_by_paragraphs = pdf.translate_paragraphs(merged_text)
    pdf.save_translated(translated_by_paragraphs, "output/translated_by_paragraphs.txt")

    translated_by_blocks = pdf.translate_logical_blocks(merged_text)
    pdf.save_translated(translated_by_blocks, "output/translated_by_blocks.txt")
