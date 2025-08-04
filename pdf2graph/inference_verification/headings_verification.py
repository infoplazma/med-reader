import os

from core.utils import pretty_print_json
from pdf2graph.inference import check_test_samples, extract_marked_texts
from pdf2graph.utils import load_model


MARKER_ATTR = 'is_heading'

# --- ПУТИ К ФАЙЛАМ ---
MODEL_DIR = "../models"
MODEL_PATH: str = os.path.join(MODEL_DIR, "heading_tree_model.joblib")
MODEL_PATH: str = os.path.join(MODEL_DIR, "heading_forest_model.joblib")
# MODEL_PATH: str = os.path.join(MODEL_DIR, "heading_mlp_model.joblib")

BOOKS_DIR = "../../data/books/en_ext"

PDF_SAMPLES = [
    # ("Guide-to-Common-Childhood-Infections-2023_Final-Approved.pdf", [12, ]),
    # ("Easy Paediatrics.pdf", [196, 197, 198]),
    # ("Paediatrics-and-Child-Health.pdf", [19, ]),
    # ("Manual_of_childhood_infections.pdf", [46, 48, 492]),
    # ("Oxford-Handbook-of-Pediatrics.pdf", [460]),
    # ("2022, CURRENT Medical Diagnosis and Treatment- Original.pdf", [52]),
    ("current_diagnosis_and_treatment_pediatrics.pdf", [112]),
    ("Illustrated-Textbook-of-Paediatrics-6th-ed.pdf", [313])
]

cls = load_model(MODEL_PATH)
print(f"{cls.__class__.__name__}")

# res = check_test_samples(HEADING_SAMPLES, cls, marker_attr=MARKER_ATTR)
# pretty_print_json(res)

for pdf_sample in PDF_SAMPLES:
    pdf_path = os.path.join(BOOKS_DIR, pdf_sample[0])
    pages = pdf_sample[1]
    print("="*180)
    print(f"Testing '{pdf_sample[0]}'....")

    headings = extract_marked_texts(pdf_path, pages, cls, MARKER_ATTR)
    pretty_print_json(headings)
