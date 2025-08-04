import os
import numpy as np
from typing import List, Any, Tuple

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

from core.utils import load_json
from pdf2graph.preprocessing.vectorization import vectorize_sample_list, save_dataset, load_dataset
from pdf2graph.utils import save_model

# === ОПИСАНИЕ ===
# Скрипт загружает json-данные, векторизует их, сохраняет на диск,
# обучает ансамбль деревьев (лес) и оценивает на тестовой выборке по нескольким метрикам.

# --- ПУТИ К ФАЙЛАМ ---
DATA_DIR = "../data"
MODEL_DIR = "../models"

SAMPLES_PATH: str = os.path.join(DATA_DIR, "footer_samples.json")
LABELS_PATH: str = os.path.join(DATA_DIR, "footer_labels.json")
DATASET_PATH: str = os.path.join(DATA_DIR, "footer_dataset.npz")
MODEL_PATH: str = os.path.join(MODEL_DIR, "footer_rf_model.joblib")

# --- ЗАГРУЗКА ДАННЫХ ---
samples: List[Any] = load_json(SAMPLES_PATH)
labels: List[int] = load_json(LABELS_PATH)
if samples is None or labels is None:
    exit(5)

# --- ВЕКТОРИЗАЦИЯ ДАННЫХ ---
print("\nВекторизация...")
print(f"samples: {len(samples)}  labels: {len(labels)}")

features: List[np.ndarray] = vectorize_sample_list(samples)
print(f"features: {len(features)}  labels: {len(labels)}")

save_dataset(features, labels, DATASET_PATH)
X: np.ndarray
y: np.ndarray
X, y = load_dataset(DATASET_PATH)
print(f"X.shape = {X.shape}  y.shape = {y.shape}")
assert X.shape[0] == len(y), "Размерность X и y не совпадает!"

# --- СПЛИТ НА ТРЕН И ТЕСТ ---
X_train: np.ndarray
X_test: np.ndarray
y_train: np.ndarray
y_test: np.ndarray

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.1, random_state=42, stratify=y
)

# --- ТРЕНИРОВКА АНСАМБЛЯ ДЕРЕВЬЕВ ---
print("\nTraining Random Forest...")
clf = RandomForestClassifier(
    n_estimators=100,         # Количество деревьев
    max_depth=10,             # Максимальная глубина деревьев
    class_weight="balanced",  # Балансировка классов
    random_state=42,
    n_jobs=-1                 # Использовать все CPU
)
# clf.fit(X_train, y_train)
clf.fit(X, y)

# --- ПРЕДСКАЗАНИЕ И МЕТРИКИ ---
print(f"\n=== Оценка на тренировочной выборке ===")
print("Accuracy (train):", clf.score(X_train, y_train))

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
print("Классификационный отчет:")
print(classification_report(y_test, y_pred, digits=4))

# --- СОХРАНЕНИЕ МОДЕЛИ ---
MODEL_PATH = os.path.abspath(MODEL_PATH)
save_model(clf, MODEL_PATH)
print(f"Модель сохранена в: {MODEL_PATH}")
