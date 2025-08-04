import os
import json
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import PyPDF2
from pathlib import Path
import re


class MedicalPDFParser:
    """
    Класс для парсинга PDF-файлов с медицинскими статьями и разбиения их на тематические блоки.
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

        with open(self.pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            full_text = ""
            for page in pdf_reader.pages:
                page_text = page.extract_text() or ""
                full_text += page_text
        print(f"Извлечение текста завершено. Общая длина: {len(full_text)} символов")
        return full_text

    def split_into_sections(self, text: str) -> None:
        lines = text.split('\n')
        current_section: Optional[str] = None
        current_content: List[str] = []
        order_counter = 1

        header_pattern = re.compile(
            r"^\s*(" + "|".join(map(re.escape, self.SECTION_HEADERS)) + r")\b",
            re.IGNORECASE
        )

        for i, line in enumerate(lines):
            line = line.strip()
            match = header_pattern.match(line)
            if match:
                header = match.group(1)
                if current_section and current_content:
                    self.sections[current_section] = current_content
                    print(f"Сохранена секция: {current_section}, строк: {len(current_content)}")
                current_section = next(h for h in self.SECTION_HEADERS if h.lower() == header.lower())
                current_content = [line]
                if not any(section == current_section for section, _ in self.section_order):
                    self.section_order.append((current_section, order_counter))
                    order_counter += 1
                    print(f"Найден новый заголовок: {current_section} (порядок {order_counter - 1}) на строке {i + 1}")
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
            # Создает папку data если она отсутствует
            data_dir = Path(output_path).parent
            data_dir.mkdir(parents=True, exist_ok=True)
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

    ARTICLE_PATH = ARTICLE_PATHS[0]
    output_file = "./output/fast_parsed_article.json"

    parser = MedicalPDFParser(ARTICLE_PATH)

    try:
        parser.parse(output_file)
        parser.print_summary()
    except Exception as e:
        print(f"Произошла ошибка: {e}")
