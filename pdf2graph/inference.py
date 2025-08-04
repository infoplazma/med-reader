"""
Модуль для классификации и маркировки спанов (текстовых блоков) в PDF-документе.
Содержит функции:
 - mark_span_type: добавляет строковой тип (например, "footer") к спанам по классификации.
 - add_span_attr: добавляет булевый флаг по классификации.
 - prepare_sample_list: формирует входные данные для векторизации и инференса модели.
Используется для задач типа "найди все футеры", "найди заголовки", "отметь боксы по признаку".
"""
import os
from typing import Any, Tuple, List, Dict, Optional
from collections import defaultdict

from tqdm import tqdm
# from alive_progress import alive_bar
from sklearn.base import BaseEstimator

from block_parser.block_fun.headers_extractor import get_main_text_properties
from pdf2graph.preprocessing.span_parser import extract_spans
from pdf2graph.preprocessing.data_preprocessing import compute_page_areas
from pdf2graph.preprocessing.vectorization import vectorize_sample_list


def add_span_marker_attr(spans: List[Dict[str, Any]], model: BaseEstimator, marker_attr: str) -> List[Dict[str, Any]]:
    """
    Добавляет булевый атрибут к каждому спану в списке на основании классификации моделью.

    :param spans:
        Список спанов (dict-объектов), которые нужно классифицировать.
    :param model:
        Тренированный классификатор (любой sklearn-совместимый, например DecisionTreeClassifier или RandomForestClassifier).
    :param marker_attr:
        Имя атрибута, который будет добавлен в каждый спан.
        Для спанов, которые классифицированы как положительный класс (predict == 1), attr будет True, иначе — False.
    :return:
        Обновлённый список спанов, где для каждого спана добавлен ключ attr: True/False.
    """
    # Готовим список кортежей для векторизации (каждый — (span, main_style, given_area, block_spans))
    print("Vectorization...")
    sample_list = prepare_sample_list(spans)
    X = vectorize_sample_list(sample_list)
    assert len(spans) == len(X), "Длина спанов и векторов не совпадает!"

    # Для каждого спана запускаем классификацию, выставляем булевый флаг
    for span, x in tqdm(zip(spans, X), desc="Classification", total=len(spans)):  # file=sys.stdout
        prediction = model.predict([x])
        span[marker_attr] = True if prediction == [1] else False
    return spans


def mark_span_type(spans: List[Dict[str, Any]], model: BaseEstimator, marker: str) -> List[Dict[str, Any]]:
    """
    Классифицирует и маркирует тип спана с помощью модели.
    :param spans: Список спанов (dict-объектов), которые нужно классифицировать.
    :param model: Тренированный классификатор (например, дерево или лес).
    :param marker: Строка, которой маркируются "особые" спаны (например, "footer").
    :return: Обновлённый список спанов с ключом "type".
    """
    sample_list = prepare_sample_list(spans)
    X = vectorize_sample_list(sample_list)
    assert len(spans) == len(X), "Длина спанов и векторов не совпадает!"
    for span, x in zip(spans, X):
        prediction = model.predict([x])
        # print(f"{span['text'] = } {prediction = }")
        if prediction == [1]:
            span["type"] = marker
        elif "type" not in span:
            span["type"] = "text"
    return spans


def prepare_sample_list(spans: List[Dict[str, Any]]) -> List[
    Tuple[Any, Any, Tuple[float, float, float, float], List[Dict[str, Any]]]]:
    """
    Формирует список аргументов (tuple), подходящих для vectorize_sample_list и предсказания модели.
    Каждый tuple: (span, main_style, given_area, block_spans)
    - span: текущий спан (dict)
    - main_style: стиль текста страницы (dict)
    - given_area: кортеж с bbox страницы (x0, y0, x1, y1)
    - block_spans: все спаны данного блока

    :param spans: Список спанов одной pdf или одного диапазона страниц.
    :return: Список кортежей для векторизации.
    """
    main_style = get_main_text_properties(spans)  # единый стиль для всех спанов
    page_areas = compute_page_areas(spans)  # bbox для каждой страницы

    pages = defaultdict(list)
    for span in spans:
        page_num = span["page_number"]
        pages[page_num].append(span)

    sample_list = []
    for page_num, page_spans in pages.items():
        # Группировка спанов по блокам (block_index) только внутри страницы
        block_map = defaultdict(list)
        for span in page_spans:
            idx = span["block_index"]
            block_map[idx].append(span)
        given_area = tuple(page_areas[page_num])

        for span in page_spans:
            block_spans = block_map[span["block_index"]]
            # Формируем sample для данного спана
            sample = (
                span,
                main_style,
                given_area,
                block_spans
            )
            sample_list.append(sample)

    return sample_list


def check_test_samples(
    test_samples: Dict[str, Any],
    model: BaseEstimator,
    marker_attr: str
) -> List[Dict[str, Any]]:
    """
    Проверяет, правильно ли модель находит таргетные тексты на страницах PDF.
    :param test_samples: структура с описанием тестовых примеров (src_dir, sources).
    :param model: обученный классификатор (sklearn-compatible).
    :param marker_attr: атрибут, который выставляется True/False в каждом спане.
    :return: список результатов по каждой книге, по каждой странице: positive/negative таргетные тексты.
    """
    results = []
    src_dir = test_samples['src_dir']
    for source in test_samples["sources"]:
        pdf_path = source["pdf_path"]
        abs_pdf_path = os.path.join(src_dir, pdf_path)
        page_samples = source["samples"]  # {page: [text1, text2, ...], ...}
        page_numbers = list(page_samples.keys())

        # Извлекаем все спаны на интересующих страницах
        spans = extract_spans(abs_pdf_path, page_numbers=page_numbers)
        # Классифицируем все спаны
        mr_spans = add_span_marker_attr(spans, model, marker_attr)

        # Для быстрого доступа группируем спаны по странице и по положительности
        spans_by_page = defaultdict(list)
        for span in mr_spans:
            spans_by_page[span["page_number"]].append(span)

        test_result = dict()
        for page, target_texts in page_samples.items():
            found_positive = []
            found_negative = []
            # Для этой страницы - какие из целевых текстов промаркированы положительно
            page_spans = spans_by_page.get(page, [])
            texts_marked = set(
                span.get("text", "") for span in page_spans if span.get(marker_attr)
            )
            for text in target_texts:
                if text in texts_marked:
                    found_positive.append(text)
                else:
                    found_negative.append(text)
            test_result[page] = {
                "positive": found_positive,
                "negative": found_negative
            }

        results.append({
            "pdf_path": pdf_path,
            "test_result": test_result
        })

    return results


def extract_marked_texts(pdf_path: str,
                         page_numbers: List[int] | None,
                         model: BaseEstimator,
                         marker_attr: str
                         ) -> Dict[int, List[str]]:
    # Извлекаем все спаны на интересующих страницах
    spans = extract_spans(pdf_path, page_numbers=page_numbers)
    return check_test_spans(spans, model, marker_attr)


def check_test_spans(spans: List[Dict[str, Any]], model: BaseEstimator, marker_attr: str) -> Dict[int, List[str]]:
    """
    Осуществляет проверку на неразмеченных данных и выдает словарь с ключами номеров страниц и значениями в виде
    списков из текстовых значений промаркированных спанов.
    :param spans:
    :param model:
    :param marker_attr:
    :return:
    """
    mr_spans = add_span_marker_attr(spans, model, marker_attr)
    marked_text = dict()
    for span in mr_spans:
        if span[marker_attr]:
            marked_text.setdefault(span["page_number"], []).append(span.get("text", ""))

    return marked_text


# ==== Пример использования ====
# if __name__ == "__main__":
#     from core.utils import save_json, custom_print
#     from pdf2graph.utils import load_model, extract_samples
#     from pdf2graph.examples.footer_examples import FOOTER_EXAMPLES
#
#     BOOKS_DIR = "../data/books/en_ext"
#     DATA_DIR = "data"
#     MODEL_DIR = "models"
#
#     PDF_FILE = "Easy Paediatrics.pdf"
#     # PDF_FILE = "Paediatrics-and-Child-Health.pdf"
#
#     MODEL_PATH = os.path.join(MODEL_DIR, "footer_model.joblib")
#     pdf_name = PDF_FILE.replace(".pdf", "")
#
#     # Печать примеров
#     custom_print("FOOTER_EXAMPLES:", FOOTER_EXAMPLES, width=160)
#     samples = extract_samples(FOOTER_EXAMPLES, PDF_FILE)
#     custom_print("\nsamples:", samples, width=160)
#
#     page_numbers = [29] + list(samples.keys())
#     print(f"{page_numbers = }")
#
#     pdf_file_path = os.path.join(BOOKS_DIR, PDF_FILE)
#     extracted_spans = extract_spans(pdf_file_path, page_numbers=page_numbers)
#     spans_path = os.path.join(DATA_DIR, pdf_name + "_Spans.json")
#     save_json(extracted_spans, spans_path)
#
#     input("Нажмите для продолжения:")
#     cls = load_model(MODEL_PATH)
#
#     marked_spans = mark_span_type(extracted_spans, cls, "footer")
#     save_json(marked_spans, spans_path)
