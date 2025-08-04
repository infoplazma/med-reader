import os
import numpy as np
from typing import Any, List
from colorama import Fore, Style, init

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

from core.utils import save_json, load_json
from pdf2graph.preprocessing.span_parser import extract_spans
from pdf2graph.inference import add_span_marker_attr
from pdf2graph.preprocessing.data_preprocessing import preprocess_data, find_not_marked_span
from pdf2graph.preprocessing.vectorization import vectorize_sample_list, save_dataset, load_dataset
from pdf2graph.preprocessing.dataset_balancing import undersample_majority_class, oversample_minority_class
from pdf2graph.utils import save_model, filter_pdf_sources
from pdf2graph.examples.general_example import MAIN_EXAMPLES

# === ОПИСАНИЕ И КОНСТНАНТЫ ===
# Создание первоначального размеченного датасета samples, labels
USING_PREPROCESSING = False

MARKING_FLAG = 'is_heading'
CUSTOM_PDF_SOURCE = ["Oxford-Handbook-of-Pediatrics.pdf"]  # None
CUSTOM_PDF_SOURCE = None

CLS_TYPES = ["tree", "forest", "mlp"]
# Коэффициент балансировки классов, уменьшает датасет если K > 1,
# если None - не балансируется,
# если K = 1 - увеличивает датасет
K = [None, None, 1]
assert len(CLS_TYPES) == len(K), f"Несовместимость длины CLS_TYPES и K: {len(CLS_TYPES)} != {len(K)}"

# --- ПУТИ К ФАЙЛАМ ---
BOOKS_DIR = "../../data/books/en_ext"
DATA_DIR = "../data"
MODEL_DIR = "../models"

SAMPLES_PATH: str = os.path.join(DATA_DIR, "heading_samples.json")
LABELS_PATH: str = os.path.join(DATA_DIR, "heading_labels.json")
DATASET_PATH: str = os.path.join(DATA_DIR, "heading_{}_dataset.npz")
MODEL_PATH: str = os.path.join(MODEL_DIR, "heading_{}_model.joblib")
SPANS_PATH: str = os.path.join(DATA_DIR, "spans_{}.json")
UNMARKED_SPANS_PATH: str = os.path.join(DATA_DIR, "unmarked_spans.json")

# --- ТЕСТОВЫЙ ИСТОЧНИК ---
PDF_FILE = "Manual_of_childhood_infections.pdf"
PAGES = [47]


def main():
    # --- ПОДГОТОВКА ОБУЧАЮЩИХ ДАННЫХ ДЛЯ ЗАГЛАВИЙ ----
    if USING_PREPROCESSING:

        # Построение датасета для отдельного pdf источника
        if CUSTOM_PDF_SOURCE:
            main_examples = filter_pdf_sources(MAIN_EXAMPLES, CUSTOM_PDF_SOURCE)
        else:
            main_examples = MAIN_EXAMPLES

        print("\nПодготовка обучающего датасета...")
        samples, labels = preprocess_data(main_examples, MARKING_FLAG, marking_type='custom', field_name='samples', spans_path=SPANS_PATH)
        # samples, labels = preprocess_data(main_examples, MARKING_FLAG, spans_path=SPANS_PATH)
        print(f"Сгенерировано датасет для {len(samples)} образцов и {len(labels)} меток")

        save_json(samples, SAMPLES_PATH)
        save_json(labels, LABELS_PATH)

        all_spans = [sample[0] for sample in samples]
        unmarked_by_page = find_not_marked_span(all_spans, MARKING_FLAG)
        if unmarked_by_page:
            unmarked_spans = [span for spam_list in unmarked_by_page.values() for span in spam_list]
            init(autoreset=True)
            print(f"{Fore.YELLOW}WARNING: Количество неразмеченных по стилю спанов: {len(unmarked_spans)}! "
                  f"Данные будут сохранены для анализа.{Style.RESET_ALL}")
            save_json(unmarked_by_page, UNMARKED_SPANS_PATH)

    # --- ЗАГРУЗКА ДАННЫХ ---
    samples: List[Any] = load_json(SAMPLES_PATH)
    labels: List[int] = load_json(LABELS_PATH)
    print(f"Загружено датасет для {len(samples)} образцов и {len(labels)} меток")

    for cls_type, k in zip(CLS_TYPES, K):
        print(f"\nОбучение классификатора '{cls_type.upper()}'")
        print("-"*120)
        if k is None:
            samples_bal, labels_bal = list(samples), list(labels)
        elif k > 1:
            samples_bal, labels_bal = undersample_majority_class(samples, labels, minority_class=1, k=k)
        elif k == 1:
            samples_bal, labels_bal = oversample_minority_class(samples, labels, minority_class=1, k=k)

        if samples_bal is None or labels_bal is None:
            exit(5)
        print(f"Сбалансировано датасет для {len(samples_bal)} образцов и {len(labels_bal)} меток")

        # --- ВЕКТОРИЗАЦИЯ ДАННЫХ ---
        print("\nВекторизация...")
        print(f"balanced samples: {len(samples_bal)}  balanced labels: {len(labels_bal)}")

        features: List[np.ndarray] = vectorize_sample_list(samples_bal)
        print(f"features: {len(features)}  labels: {len(labels_bal)}")

        # Сохраняем на диск
        dataset_path = DATASET_PATH.format(cls_type)
        save_dataset(features, labels_bal, dataset_path)

        # Загружаем из файла в numpy-формате
        X: np.ndarray
        y: np.ndarray
        X, y = load_dataset(dataset_path)

        print(f"X.shape = {X.shape}  y.shape = {y.shape}")

        assert X.shape[0] == len(y), "Размерность X и y не совпадает!"

        # --- ТРЕНИРОВКА КЛАССИФИКАТОРОВ ---
        print("\nTraining classifier:")
        if cls_type == CLS_TYPES[0]:
            # --- ТРЕНИРОВКА ДЕРЕВА ПРИНЯТИЯ РЕШЕНИЙ ---
            print("Using DecisionTreeClassifier")
            clf = DecisionTreeClassifier(max_depth=21, class_weight="balanced", random_state=42)
        if cls_type == CLS_TYPES[1]:
            # --- ТРЕНИРОВКА АНСАМБЛЯ ДЕРЕВЬЕВ ---
            print("Using RandomForestClassifier")
            clf = RandomForestClassifier(
                n_estimators=25,  # Количество деревьев
                max_depth=19,  # Максимальная глубина деревьев
                class_weight="balanced",  # Балансировка классов
                random_state=42,
                n_jobs=-1  # Использовать все CPU
            )
        if cls_type == CLS_TYPES[2]:
            print("Using MLPClassifier")
            clf = Pipeline([
                ('scaler', StandardScaler()),
                ('mlp',
                 MLPClassifier(hidden_layer_sizes=(200, 100), max_iter=3500, early_stopping=False, random_state=42))
            ])

        print("Fitting...")
        clf.fit(X, y)

        # --- СПЛИТ НА ТРЕН И ТЕСТ ---
        X_train: np.ndarray
        X_test: np.ndarray
        y_train: np.ndarray
        y_test: np.ndarray

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        # --- ПРЕДСКАЗАНИЕ И МЕТРИКИ ---
        print(f"\n=== Оценка на тренировочной выборке ===")
        print("Accuracy:", clf.score(X_train, y_train))

        y_pred: np.ndarray = clf.predict(X_test)

        accuracy: float = accuracy_score(y_test, y_pred)
        precision: float = precision_score(y_test, y_pred, zero_division=0)
        recall: float = recall_score(y_test, y_pred, zero_division=0)
        f1: float = f1_score(y_test, y_pred, zero_division=0)

        print(f"\n=== Оценка на тестовой выборке ===")
        print(f"Accuracy : {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall   : {recall:.4f}")
        print(f"F1-score : {f1:.4f}\n")
        print(f"Классификационный отчет '{cls_type}':")
        print(classification_report(y_test, y_pred, digits=4))

        # --- СОХРАНЕНИЕ МОДЕЛИ ---
        model_path = os.path.abspath(MODEL_PATH.format(cls_type))
        save_model(clf, model_path)

        # --- ИНФЕРЕНС ---
        print(f"\n=== Инференс ===")
        pdf_file_path = os.path.join(BOOKS_DIR, PDF_FILE)
        spans = extract_spans(pdf_file_path, page_numbers=PAGES)
        print(f"BOOK:\"{PDF_FILE}\" {PAGES = }")
        spans = add_span_marker_attr(spans, clf, marker_attr=MARKING_FLAG)
        save_json(spans, SPANS_PATH.format(cls_type))


if __name__ == "__main__":
    main()
