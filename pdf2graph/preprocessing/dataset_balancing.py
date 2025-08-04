import random
from typing import List, Any, Tuple


def undersample_majority_class(
        samples: List[Any],
        labels: List[int],
        minority_class: int = 1,
        k: float = 1.0
) -> Tuple[List[Any], List[int]]:
    """
    Оставляет все элементы меньшинства и случайным образом выбирает k * их количество из majority class.
    При k=1 — баланс 50/50, при k=2 — majority в 2 раза больше minority.
    """
    assert k > 0, "Коэффициент k должен быть положительным!"

    minority_indices = [i for i, label in enumerate(labels) if label == minority_class]
    majority_indices = [i for i, label in enumerate(labels) if label != minority_class]
    print(f"Before balancing. minority_indices: {len(minority_indices)}  majority_indices: {len(majority_indices)}")

    n_majority_to_keep = int(len(minority_indices) * k)
    n_majority_to_keep = min(n_majority_to_keep, len(majority_indices))  # не больше, чем есть

    random.shuffle(majority_indices)
    keep_majority = majority_indices[:n_majority_to_keep]

    final_indices = sorted(minority_indices + keep_majority)

    balanced_args = [samples[i] for i in final_indices]
    balanced_labels = [labels[i] for i in final_indices]

    combined = list(zip(balanced_args, balanced_labels))
    random.shuffle(combined)
    balanced_args, balanced_labels = zip(*combined)

    # Найти индексы для двух классов после балансировки
    n_min = sum(1 for l in balanced_labels if l == minority_class)
    n_maj = sum(1 for l in balanced_labels if l != minority_class)
    print(f"After balancing. minority_indices: {n_min}  majority_indices: {n_maj}")

    return list(balanced_args), list(balanced_labels)


def oversample_minority_class(
    samples: List[Any],
    labels: List[int],
    minority_class: int = 1,
    k: float = 1.0
) -> Tuple[List[Any], List[int]]:
    """
    Копирует minority_class до размера k * majority_class.
    При k=1 — баланс 50/50, при k=2 — minority в 2 раза больше majority.
    """
    assert k > 0, "Коэффициент k должен быть положительным!"

    minority_args = [samples[i] for i, l in enumerate(labels) if l == minority_class]
    minority_labels = [labels[i] for i, l in enumerate(labels) if l == minority_class]
    majority_args = [samples[i] for i, l in enumerate(labels) if l != minority_class]
    majority_labels = [labels[i] for i, l in enumerate(labels) if l != minority_class]
    majority_count = len(majority_args)
    n_minority_needed = int(majority_count * k)

    # Дублируем minority до нужного размера
    oversampled_args = minority_args.copy()
    oversampled_labels = minority_labels.copy()
    while len(oversampled_args) < n_minority_needed:
        idx = random.randint(0, len(minority_args) - 1)
        oversampled_args.append(minority_args[idx])
        oversampled_labels.append(minority_class)

    # Собираем вместе (очень важно: сперва majority, потом oversampled minority — не наоборот!)
    balanced_args = majority_args + oversampled_args
    balanced_labels = majority_labels + oversampled_labels

    combined = list(zip(balanced_args, balanced_labels))
    random.shuffle(combined)
    balanced_args, balanced_labels = zip(*combined)

    n_min = sum(1 for l in balanced_labels if l == minority_class)
    n_maj = sum(1 for l in balanced_labels if l != minority_class)
    print(f"After balancing. minority_indices: {n_min}  majority_indices: {n_maj}")

    return list(balanced_args), list(balanced_labels)

