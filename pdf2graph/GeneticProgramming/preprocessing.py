import os
from typing import Tuple, List, Dict, Any
from collections import defaultdict

from core.utils import pretty_print_json, custom_print
from block_parser.block_fun.headers_extractor import get_main_text_properties
from pdf2graph.GeneticProgramming.span_parser import extract_spans


def preprocess_data(inputs: Dict[str, Any]) -> Tuple[List[Tuple], List[int]]:
    gp_args, gp_labels = [], []
    page_num_offset = 0
    src_dir = inputs['src_dir']
    for source in inputs["sources"]:
        pdf_path = source["pdf_path"]
        print(f"pdf source: \"{pdf_path}\"...")
        pdf_path = os.path.join(src_dir, pdf_path)

        # Построим маппинг старых номеров в новые
        page_map = {old: i + page_num_offset for i, old in enumerate(source["samples"].keys(), start=1)}
        page_numbers = list(source["samples"].keys())

        print(f"{page_map = }")
        print(f"{page_numbers = }")

        samples = {page_map[k]: v for k, v in source["samples"].items()}

        spans = extract_spans(pdf_path, page_numbers=page_numbers)
        for span in spans:
            span["page_number"] = page_map[span["page_number"]]
            span["source"] = pdf_path

        page_num_offset += len(source["samples"])

        all_spans = extract_spans(pdf_path)
        main_style = get_main_text_properties(all_spans)
        custom_print("main_style", main_style)

        mr_spans = mark_footer(spans, samples)
        page_areas = compute_page_areas(mr_spans)
        custom_print("page_areas", page_areas)

        args, labels = prepare_gp_args(mr_spans, page_areas, main_style)
        gp_args.extend(args)
        gp_labels.extend(labels)
    return gp_args, gp_labels


def mark_footer(spans: List[Dict[str, Any]], samples: Dict[int, List[str]]) -> List[Dict[str, Any]]:
    """
    Маркирует спаны, являющиеся футерами, по предоставленному списку текстов для каждой страницы.
    :param spans: список всех спанов (dict с "text", "page_number", ...)
    :param samples: словарь {page_number: [footer_text1, footer_text2, ...]} - размеченные данные
    :return: новый список спанов с добавленным ключом "is_footer": True/False
    """
    marked_spans = []
    # Фильтруем только нужные страницы
    sorted_spans = [dict(span) for span in spans if span["page_number"] in samples]
    for page_number, texts in samples.items():
        found_texts = []
        for span in sorted_spans:
            if span["page_number"] == page_number:
                span["is_footer"] = False
                marked_spans.append(span)
                for text in texts:
                    if span["text"] == text:
                        span["is_footer"] = True
                        found_texts.append(text)
        if len(found_texts) != len(texts):
            not_found = [t for t in texts if t not in found_texts]
            raise ValueError(f"На странице '{page_number}' не найден(ы) текст(ы): '{not_found}'")
    return marked_spans


def compute_page_areas(spans: List[Dict[str, Any]]) -> Dict[int, Tuple[float, float, float, float]]:
    """
    Для каждой страницы вычисляет минимальный ограничивающий прямоугольник по всем спанам.
    :param spans: список всех спанов документа
    :return: словарь {page_number: (x0, y0, x1, y1)}
    """
    page_boxes = defaultdict(list)
    for span in spans:
        page_boxes[span["page_number"]].append(span["bbox"])

    page_areas = {}
    for page, bboxes in page_boxes.items():
        x0 = min(b[0] for b in bboxes)
        y0 = min(b[1] for b in bboxes)
        x1 = max(b[2] for b in bboxes)
        y1 = max(b[3] for b in bboxes)
        page_areas[page] = (x0, y0, x1, y1)
    return page_areas


def prepare_gp_args(
        spans: List[Dict[str, Any]],
        page_areas: Dict[int, Tuple[float, float, float, float]],
        main_style: Dict[str, Any]
) -> Tuple[List[Tuple], List[int]]:
    """
    Формирует список аргументов для GP и список меток (is_footer) для всех спанов.
    :param spans: список всех спанов (уже размеченных как footer/not)
    :param page_areas: {page_number: (x0, y0, x1, y1)}
    :param main_style: словарь основного стиля страницы/документа
    :return: (args_list, labels)
    """
    # Группируем спаны по страницам
    pages = defaultdict(list)
    for span in spans:
        page_num = span["page_number"]
        pages[page_num].append(span)

    args_list = []
    labels = []

    for page_num, page_spans in pages.items():
        # Группируем по block_index только в рамках одной страницы
        block_map = defaultdict(list)
        for span in page_spans:
            idx = span["block_index"]
            block_map[idx].append(span)

        given_area = tuple(page_areas[page_num])

        for span in page_spans:
            block_spans = block_map[span["block_index"]]
            # Формируем аргументы как (span, main_style, given_area, block_spans)
            args = (
                span,  # dict: полный объект спана
                main_style,  # dict: основной стиль
                given_area,  # tuple: (x0, y0, x1, y1)
                block_spans  # list[dict]: все спаны этого блока
            )
            args_list.append(args)
            # Используем 1/0, по умолчанию неразмеченные считаем не футером
            labels.append(int(span.get("is_footer", False)))
    return args_list, labels


def normalize_args_list(args_list: List[Tuple[Any, Any, Any, Any]]) -> List[Tuple[Dict, Dict, Tuple, List]]:
    """
    Приводит аргументы к нужным типам
    :param args_list:
    :return:
    """
    norm_list = []
    for i, arg in enumerate(args_list):
        span = arg[0]
        main_style = arg[1]
        given_area = arg[2]
        block_spans = arg[3]

        # Проверки (опционально)
        assert isinstance(span, dict), f'arg[{i}][0] не dict, а {type(span)}'
        assert isinstance(main_style, dict), f'arg[{i}][1] не dict, а {type(main_style)}'

        if isinstance(given_area, list):
            given_area = tuple(given_area)
        assert isinstance(given_area, tuple), f'arg[{i}][2] не tuple, а {type(given_area)}'

        if not isinstance(block_spans, list):
            block_spans = list(block_spans)
        assert isinstance(block_spans, list), f'arg[{i}][3] не list, а {type(block_spans)}'

        norm_list.append((span, main_style, given_area, block_spans))
    return norm_list


# ==== Пример использования ====
if __name__ == "__main__":
    import json
    from pdf2graph.GeneticProgramming.dataset_balancing import undersample_majority_class

    INPUTS = {
        "src_dir": "../../data/books/en_ext",
        "sources": [
            {"pdf_path": "Paediatrics-and-Child-Health.pdf",
             "samples": {
                 55: ["48", "Part 2", "A paediatric toolkit", "2"],
                 56: ["Developmental assessment", "Chapter 4", "49", "2"],
                 6: []
             }
             },
            # {"pdf_path": "Easy Paediatrics.pdf",
            #  "samples": {
            #      33: ["Development", "20"],
            #      19: ["History and Examination", "6"],
            #      21: ["History and Examination", "8"],
            #      48: ["Genetic disorders", "35"],
            #      53: ["Genetics", "40"],
            #      5: []
            #  }
            #  },
            # {"pdf_path": "Manual_of_childhood_infections.pdf",
            #  "samples": {
            #      40: ["FURTHER READING"],
            #      41: ["Chapter 2"],
            #      42: ["CLASSES OF ANTIFUNGAL DRUGS"],
            #      45: ["CHAPTER 2", "Antifungal drugs"],
            #      46: ["ITRACONAZOLE"],
            #      4: []
            #  }
            #  }
        ]
    }

    gp_args, gp_labels = preprocess_data(INPUTS)
    # gp_args, gp_labels = undersample_majority_class(gp_args, gp_labels)

    gp_args_path = "./data/gp_args.json"
    # with open(gp_args_path, 'w', encoding='utf-8') as file:
    #     json.dump(gp_args, file, ensure_ascii=False, indent=4)
    #     print(f"Данные gp_args успешно сохранены в {gp_args_path}")
    #
    # gp_labels_path = "./data/gp_labels.json"
    # with open(gp_labels_path, 'w', encoding='utf-8') as file:
    #     json.dump(gp_labels, file, ensure_ascii=False, indent=4)
    #     print(f"Данные labels успешно сохранены в {gp_labels_path}")

    # pdf_file_path = os.path.join(BOOKS_DIR, PDF_FILE)
    #
    # extracted_spans = extract_spans(pdf_file_path, page_numbers=PAGES)
    # print(f"BOOK: \"{PDF_FILE}\"")
    #
    # main_style = get_main_text_properties(extracted_spans)
    # custom_print("main_style", main_style)
    #
    # print("=" * 80)
    # mr_spans = mark_footer(extracted_spans, FOOTER_TEXTS)
    # custom_print("marked_spans", mr_spans)
    #
    # page_areas = compute_page_areas(mr_spans)
    # custom_print("page_areas", page_areas)
    #
    # gp_args, gp_labels = prepare_gp_args(mr_spans, page_areas, main_style)
    print(f"Подготовлено {len(gp_args)} примеров для GP. Пример первого аргумента:")
    pretty_print_json(gp_args[0])  # печатаем только сам спан (dict)
    print("Первая метка (footer?):", gp_labels[0])

    # Теперь gp_args можно подавать на вход evolved_predict
    # evolved_predict(*gp_args[0])
