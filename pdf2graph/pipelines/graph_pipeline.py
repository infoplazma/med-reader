import os

from core.utils import save_json
from pdf2graph.utils import load_model, filter_pdf_sources, split_spans_by_page
from pdf2graph.pipelines import heading_pipeline
from pdf2graph.pipelines import contents_pipeline
from pdf2graph.examples.general_example import MAIN_EXAMPLES
from pdf2graph.inference import add_span_marker_attr
from pdf2graph.preprocessing.span_parser import extract_spans
from pdf2graph.preprocessing.level_setter import mark_spans_with_levels
from pdf2graph.markdown_creator import create_markdown_doc

from pdf2graph.chunks.chunks_preprocessing import split_markdown_into_chunks
from pdf2graph.chunks.vector_chunk_index import VectorChunkIndex

# === ОПИСАНИЕ И КОНСТНАНТЫ ===
TRAIN_HEADING_CLS = False
CONTENTS_HEADING_CLS = False

HEADING_MARKING_FLAG = 'is_heading'
CONTENTS_MARKING_FLAG = 'is_content'

CLS_TYPES = ["tree", "forest", "mlp"]
HEADING_CLS_TYPE = CLS_TYPES[1]
CONTENTS_CLS_TYPE = CLS_TYPES[1]

CUSTOM_PDF_SOURCE = [
    "Guide-to-Common-Childhood-Infections-2023_Final-Approved.pdf",
    "Easy Paediatrics.pdf",
    # "Illustrated-Textbook-of-Paediatrics-6th-ed.pdf",
    # "current_diagnosis_and_treatment_pediatrics.pdf",
    # "Oxford-Handbook-of-Pediatrics.pdf",
]  # None
# CUSTOM_PDF_SOURCE = None

# === ТРЕНИРОВКА КЛАССИФИКАТОРОВ ===
if TRAIN_HEADING_CLS:
    heading_pipeline.main()
if CONTENTS_HEADING_CLS:
    contents_pipeline.main()

# === ПУТИ К ФАЙЛАМ ===
DATA_DIR = "../data"
MODEL_DIR = "../models"
MARKDOWN_DIR = "../data/markdowns/"

# === БАЗЫ ДАННЫХ ===
MONGO_URL = "mongodb://localhost:27017"
DB_NAME = "mydatabase"
COLLECTION_NAME = "chunks"
FAISS_PATH = "chunks.index"

HEADING_MODEL_PATH: str = os.path.join(MODEL_DIR, f"heading_{HEADING_CLS_TYPE}_model.joblib")
CONTENTS_MODEL_PATH: str = os.path.join(MODEL_DIR, f"contents_{CONTENTS_CLS_TYPE}_model.joblib")
SPANS_PATH: str = os.path.join(DATA_DIR, "spans.json")


def main():
    # === ЗАГРУЗКА ДАННЫХ И МОДЕЛЕЙ ===
    heading_cls = load_model(HEADING_MODEL_PATH)
    print(f"heading_cls: {heading_cls.__class__.__name__} is loaded")
    contents_cls = load_model(CONTENTS_MODEL_PATH)
    print(f"contents_cls: {contents_cls.__class__.__name__} is loaded")

    src_dir = MAIN_EXAMPLES["src_dir"]
    if CUSTOM_PDF_SOURCE:
        main_examples = filter_pdf_sources(MAIN_EXAMPLES, CUSTOM_PDF_SOURCE)
    else:
        main_examples = MAIN_EXAMPLES

    # === СОЗДАНИЯ ИНДЕКСА ВЕКТОРНОЙ БД ===
    faiss_path = os.path.join(DATA_DIR, FAISS_PATH)
    index = VectorChunkIndex(MONGO_URL, DB_NAME, COLLECTION_NAME, faiss_path)

    for source in main_examples["sources"]:
        # === МАРКИРОВКА СПАНОВ ===
        pdf_file = source["pdf_path"]
        contents = source["contents"]
        start_key = next(iter(contents["start"]))
        print(f"\nMarkup \"{pdf_file}\"")
        print("-"*170)
        pdf_file_path = os.path.join(src_dir, pdf_file)
        spans = extract_spans(pdf_file_path)
        # headings
        print("Headings markup...")
        spans = add_span_marker_attr(spans, heading_cls, marker_attr=HEADING_MARKING_FLAG)
        # contents
        print("Contents markup...")
        spans1, spans2 = split_spans_by_page(spans=spans, page_number=20)
        _, spans1 = split_spans_by_page(spans=spans1, page_number=start_key)
        spans = add_span_marker_attr(spans1, contents_cls, marker_attr=CONTENTS_MARKING_FLAG) + spans2
        # spans = add_span_marker_attr(spans, contents_cls, marker_attr=CONTENTS_MARKING_FLAG)
        print("Levels markup...")
        spans = mark_spans_with_levels(spans, HEADING_MARKING_FLAG)
        save_json(spans, SPANS_PATH)

        print("\nMarkdown document creating...")
        print("-" * 170)
        markdown_doc = create_markdown_doc(spans, source=pdf_file)
        markdown_doc_path = os.path.join(MARKDOWN_DIR, pdf_file.replace(".pdf", ".md"))
        with open(markdown_doc_path, "w", encoding="utf-8") as f:
            f.write(markdown_doc)
            print(f"Markdown document saved '{markdown_doc_path}'")

        print("\nMarkdown document splitting into chunks...")
        print("-" * 170)
        chunks = split_markdown_into_chunks(markdown_doc)
        chunks_path = os.path.join(DATA_DIR, pdf_file.replace(".pdf", ".chunks.json"))
        save_json(chunks, chunks_path)

        print("\nFilling databases...")
        print("-" * 170)
        # Добавление данных в MongoDB и FAISS-индекс
        index.add_chunks(chunks)
        # --- Восстановить FAISS-индекс из MongoDB, если он пустой ---
        if index.index.ntotal == 0:
            print("FAISS index пустой. Восстанавливаю из MongoDB...")
            index.rebuild_faiss_from_mongo()
            print("FAISS восстановлен.")


if __name__ == "__main__":
    main()
