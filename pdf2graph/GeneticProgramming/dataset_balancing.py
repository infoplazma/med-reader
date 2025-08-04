import random
from typing import List, Any, Tuple


def undersample_majority_class(
        gp_args: List[Any],
        gp_labels: List[int],
        minority_class: int = 1
) -> Tuple[List[Any], List[int]]:
    """
    Оставляет все элементы меньшинства (minority_class, например, футеры)
    и случайным образом выбирает такое же количество элементов из majority class (например, нефутеры).
    """
    # Найти индексы для двух классов до балансировки
    minority_indices = [i for i, label in enumerate(gp_labels) if label == minority_class]
    majority_indices = [i for i, label in enumerate(gp_labels) if label != minority_class]
    print(f"Before balancing. minority_indices: {len(minority_indices)}  majority_indices{len(majority_indices)}")

    # Перемешать majority и выбрать столько же, сколько minority
    random.shuffle(majority_indices)
    keep_majority = majority_indices[:len(minority_indices)]

    # Объединить индексы
    final_indices = sorted(minority_indices + keep_majority)

    # Сбалансированные данные
    balanced_args = [gp_args[i] for i in final_indices]
    balanced_labels = [gp_labels[i] for i in final_indices]

    combined = list(zip(balanced_args, balanced_labels))
    random.shuffle(combined)
    balanced_args, balanced_labels = zip(*combined)

    # Найти индексы для двух классов после балансировки
    minority_indices = [i for i, label in enumerate(balanced_labels) if label == minority_class]
    majority_indices = [i for i, label in enumerate(balanced_labels) if label != minority_class]
    print(f"After balancing. minority_indices: {len(minority_indices)}  majority_indices{len(majority_indices)}")

    return balanced_args, balanced_labels


def oversample_minority_class(
    gp_args: List[Any],
    gp_labels: List[int],
    minority_class: int = 1
) -> Tuple[List[Any], List[int]]:
    """
    Увеличивает количество элементов меньшинства (minority_class, напр. футеры),
    копируя их до количества majority class (например, нефутеров).
    """
    minority_args = [gp_args[i] for i, l in enumerate(gp_labels) if l == minority_class]
    minority_labels = [gp_labels[i] for i, l in enumerate(gp_labels) if l == minority_class]
    majority_count = sum(1 for l in gp_labels if l != minority_class)

    # Дублируем minority
    oversampled_args = minority_args.copy()
    oversampled_labels = minority_labels.copy()
    while len(oversampled_args) < majority_count:
        idx = random.randint(0, len(minority_args) - 1)
        oversampled_args.append(minority_args[idx])
        oversampled_labels.append(minority_class)

    # Собираем вместе
    balanced_args = [gp_args[i] for i, l in enumerate(gp_labels) if l != minority_class] + oversampled_args
    balanced_labels = [l for l in gp_labels if l != minority_class] + oversampled_labels

    combined = list(zip(balanced_args, balanced_labels))
    random.shuffle(combined)
    balanced_args, balanced_labels = zip(*combined)

    return balanced_args, balanced_labels
