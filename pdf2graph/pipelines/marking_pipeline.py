import os

from core.utils import save_json, load_json, pretty_print_json
from pdf2graph.utils import load_model, filter_pdf_sources
from pdf2graph.inference import add_span_marker_attr
from pdf2graph.preprocessing.span_parser import extract_spans
from pdf2graph.preprocessing.level_setter import define_level_styles, mark_spans_with_levels
from pdf2graph.examples.general_example import MAIN_EXAMPLES

# === ОПИСАНИЕ ===
# Скрипт загружает json-данные, векторизует их, сохраняет на диск,
# обучает дерево решений и оценивает на тестовой выборке по нескольким метрикам.

CLS_TYPES = ["tree", "forest", "mlp"]
CLS_TYPE = CLS_TYPES[0]

PDF_FILE = "Illustrated-Textbook-of-Paediatrics-6th-ed.pdf"
PAGES = [26]

MARKING_FLAG = 'is_heading'

# --- ПУТИ К ФАЙЛАМ ---
BOOKS_DIR = "../../data/books/en_ext"
DATA_DIR = "../data"
MODEL_DIR = "../models"
MODEL_PATH: str = os.path.join(MODEL_DIR, f"heading_{CLS_TYPE}_model.joblib")
SPANS_PATH: str = os.path.join(DATA_DIR, "spans.json")

clf = load_model(MODEL_PATH)

# --- ИНФЕРЕНС ---
print(f"\n=== Инференс ===")
print("Level styles...")
sorted_heading_example = filter_pdf_sources(MAIN_EXAMPLES, [PDF_FILE])
all_level_styles = define_level_styles(sorted_heading_example)
level_styles = all_level_styles[PDF_FILE]

print("=" * 180)
print("level_styles:")
pretty_print_json(level_styles)

print("\nMarkup...")
pdf_file_path = os.path.join(BOOKS_DIR, PDF_FILE)
spans = extract_spans(pdf_file_path, page_numbers=PAGES)
print(f"BOOK:\"{PDF_FILE}\" {PAGES = }")
spans = add_span_marker_attr(spans, clf, marker_attr=MARKING_FLAG)
spans = mark_spans_with_levels(spans, level_styles, MARKING_FLAG)
save_json(spans, SPANS_PATH)
