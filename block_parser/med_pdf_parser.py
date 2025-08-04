import json
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import re
from pdf2image import convert_from_path
import pytesseract
from tqdm import tqdm
import os


class MedicalPDFParser:
    """
    Класс для парсинга PDF-файлов с медицинскими статьями и разбиения их на тематические блоки с использованием OCR.
    """

    SECTION_HEADERS: List[str] = [
        "Abstract", "Introduction", "Background", "Methods", "Materials and Methods",
        "Results", "Discussion", "Conclusion", "Conclusions", "References",
        "Acknowledgements", "Acknowledgment", "Funding", "Conflicts of Interest",
        "Conflict of Interest", "Appendix", "Supplementary Material", "Literature Review",
        "Case Study", "Methodology", "Data Analysis", "Results and Discussion",
        "Experts' Opinion", "Clinical Significance", "Authors' Contributions"
    ]

    def __init__(self, pdf_path: str) -> None:
        self.pdf_path = Path(pdf_path)
        self.sections: Dict[str, List[str]] = {}
        self.section_order: List[Tuple[str, int]] = []

    def extract_text(self) -> str:
        if not self.pdf_path.exists():
            raise FileNotFoundError(f"Файл {self.pdf_path} не найден")

        images = convert_from_path(self.pdf_path)
        full_text = ""
        for image in images:
            page_text = pytesseract.image_to_string(image)
            full_text += page_text
        print(f"Извлечение текста завершено. Общая длина: {len(full_text)} символов")
        return full_text

    def split_into_sections(self, text: str) -> None:
        lines = text.split('\n')
        current_section: Optional[str] = None
        current_content: List[str] = []
        order_counter = 1
        in_title = True

        # Регулярное выражение: гибкость к пробелам и отдельным строкам
        header_pattern = re.compile(
            r"^\s*(?:\d+\.\s*)?(" + "|".join(r"\s*".join(h) for h in self.SECTION_HEADERS) + r")\s*$",
            re.IGNORECASE
        )

        for i, line in tqdm(enumerate(lines), total=len(lines), desc="Парсинг строк"):
            line = line.strip()
            if in_title and line and not any(auth in line for auth in ["Kuravi", "Shah", "Archana", "Suvarna"]):
                in_title = False

            if in_title and "Discussion" in line:
                continue

            match = header_pattern.match(line)
            if match:
                try:
                    header_raw = match.group(1)
                    header_clean = re.sub(r'\s+', '', header_raw, flags=re.IGNORECASE)
                    header = next(h for h in self.SECTION_HEADERS if re.sub(r'\s+', '', h.lower()) == header_clean.lower())
                    if current_section and current_content:
                        self.sections[current_section] = current_content
                        print(f"Сохранена секция: {current_section}, строк: {len(current_content)}")
                    current_section = header
                    current_content = [line]
                    if not any(section == current_section for section, _ in self.section_order):
                        self.section_order.append((current_section, order_counter))
                        order_counter += 1
                        print(f"Найден новый заголовок: {current_section} (порядок {order_counter - 1}) на строке {i + 1}")
                except StopIteration:
                    pass
            elif current_section:
                current_content.append(line)

        if current_section and current_content:
            self.sections[current_section] = current_content
            print(f"Сохранена последняя секция: {current_section}, строк: {len(current_content)}")

    def get_json_data(self):
        # Подготовка метаданных для каждой секции
        metadata = {}
        for section, order in self.section_order:
            lines = self.sections[section]
            line_count = len(lines)
            token_count = sum(len(line.split()) for line in lines if line.strip())
            metadata[section] = {
                "order": order,
                "lines": line_count,
                "tokens": token_count
            }

        json_data = {
            "sections": self.sections,
            "metadata": metadata
        }
        return json_data

    def print_summary(self) -> None:
        print("Обнаружены секции (в порядке появления):")
        for section, order in self.section_order:
            lines = self.sections[section]
            line_count = len(lines)
            token_count = sum(len(line.split()) for line in lines if line.strip())
            print(f"{order}. \"{section}\" {line_count} строк {token_count} токенов")

    def save_to_json(self, output_path: str) -> None:
        try:
            # Создает папку output если она отсутствует
            output_dir = Path(output_path).parent
            output_dir.mkdir(parents=True, exist_ok=True)
            json_data = self.get_json_data()
            with open(output_path, 'w', encoding='utf-8') as json_file:
                json.dump(json_data, json_file, ensure_ascii=False, indent=4)
            print(f"Результат сохранен в {os.path.abspath(output_path)}")
        except IOError as e:
            raise IOError(f"Ошибка при сохранении JSON: {e}")

    def parse(self, output_json_path: str) -> None:
        text = self.extract_text()
        self.split_into_sections(text)
        self.save_to_json(output_json_path)


if __name__ == "__main__":
    ARTICLE_PATHS = [
        "../data/articles/en/Diagnosis_and_Management_of_Recurrent_Respiratory_.pdf",
        "../data/articles/en/Management_of_Respiratory_Viral_Infection_in_Child.pdf",
        "../data/articles/en/Practical Approach for the Diagnosis.pdf"
    ]

    ARTICLE_PATH = ARTICLE_PATHS[2]
    output_file = "./output/ocr_parsed_article.json"

    parser = MedicalPDFParser(ARTICLE_PATH)

    try:
        parser.parse(output_file)
        parser.print_summary()
    except Exception as e:
        print(f"Произошла ошибка: {e}")
