import os
from core.utils import custom_print, load_json, save_json, create_local_logger
from block_parser.block_fun.pdf_span_parser import get_all_spans, extract_spans_from_pages
from block_parser.block_fun.headers_extractor import (get_main_text_properties,
                                                      extract_headers_from_spans,
                                                      trim_style_dict)
from block_parser.block_fun.openai_heading_analysis import analyze_styles_with_openai_json, extract_features
from block_parser.block_fun.knowledge_graph import build_global_knowledge_graph
from block_parser.block_fun.headings_definition import define_heading_features

DEBUG = False
PAGES = None  # [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]  # [6]

BOOKS_DIR = "../../data/books/en_ext"
HEADINGS_DIR = "../../tests/data/headings"
GRAPHS_DIR = "../../tests/data/graphs"
SPANS_DIR = "../../tests/data/spans"

PDF_FILE = "Easy Paediatrics.pdf"
PDF_FILE = "Guide-to-Common-Childhood-Infections-2023_Final-Approved.pdf"
PDF_FILE = "Manual_of_childhood_infections.pdf"


HEADINGS = [
    "TROPICAL INFECTIONS",
]

# Define paths
pdf_path = os.path.join(BOOKS_DIR, PDF_FILE)
heading_styles_path = os.path.join(HEADINGS_DIR, PDF_FILE.replace(".pdf", "_heading_features.json"))
spans_path = os.path.join(SPANS_DIR, PDF_FILE.replace(".pdf", "_spans.json"))
graph_path = os.path.join(GRAPHS_DIR, PDF_FILE.replace(".pdf", "_graph.json"))
logger = create_local_logger()

########################################################################################################################
print("=" * 180)
print(f"Processing '{PDF_FILE}'...")

if DEBUG:
    print("Loading spans...")
    spans = load_json(spans_path, logger)
    main_text_props = get_main_text_properties(spans)
    print(f"\n{main_text_props = }\n")

    print("Loading heading styles...")
    heading_styles = load_json(heading_styles_path, logger)
    heading_features = extract_features(heading_styles)
    custom_print("Loaded heading features:", heading_features, width=180)
    # headings_features = define_heading_features(pdf_path, HEADINGS)
    # custom_print("manual headings_features:", headings_features, width=180)
else:
    # ------------- First stage: Create spans -------------
    print("=" * 180)
    print("Creating spans...")
    # spans = get_all_spans(pdf_path, page_numbers=PAGES)
    spans = extract_spans_from_pages(pdf_path, page_numbers=PAGES)
    # Вывод первых 5 спанов для проверки
    for span in spans[:5]:
        print(span)
    main_text_props = get_main_text_properties(spans)
    print(f"\n{main_text_props = }\n")
    # Вывод первых 5 спанов для проверки
    for span in spans[:30]:
        print(span)

    # ------------- Second stage: Create heading styles -------------
    print("=" * 180)
    print("Creating heading styles...")
    # Получаем сырые стили
    raw_styles = extract_headers_from_spans(spans, main_text_props)
    custom_print("raw_styles:", raw_styles, width=180)

    # Обрезаем стили по частоте и длине
    trimmed_styles = trim_style_dict(raw_styles, min_items=1, top_k=10, main_text_props=main_text_props)
    custom_print("trimmed_styles:", trimmed_styles, width=180)

    # ------------- Third stage: Analyzing heading styles -------------
    print("=" * 180)
    print("Analyzing heading styles...")
    # Анализируем стили
    heading_styles = analyze_styles_with_openai_json(trimmed_styles, top_n_texts=10, token_limit=3000)
    print("Detected heading styles with examples:")
    for h in heading_styles:
        print(h)

    # Извлекаем из стилей свойства заголовков
    heading_features = extract_features(heading_styles)
    custom_print("Detected heading features:", heading_features, width=180)

    print("=" * 180)
    print("Saving...")

    save_json(spans, spans_path, logger)
    save_json(heading_styles, heading_styles_path, logger)

# ------------- Fourth stage: Build knowledge graph -------------
print("=" * 180)
print("Building knowledge graph...")
# Строим граф
source = PDF_FILE.replace(".pdf", "")
graph = build_global_knowledge_graph(source, spans, heading_features)

save_json(graph, graph_path, logger)
