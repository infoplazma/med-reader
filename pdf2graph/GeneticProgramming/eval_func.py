from deap import gp
import numpy as np


def eval_individual(individual, pset, gp_args, gp_labels):
    """
    Оценивает индивидуум (GP-дерево) по метрике accuracy (или другой).
    :param individual: дерево DEAP
    :param pset: PrimitiveSetTyped
    :param gp_args: список кортежей (span, main_style, given_area, block_spans)
    :param gp_labels: список меток (0/1)
    :return: tuple из одной метрики (accuracy,)
    """
    predict = make_evolved_predict(individual, pset)
    y_pred = []
    for args in gp_args:
        try:
            # prediction (0 или 1)
            res = predict(*args)
            # Если по каким-то причинам вернулся не int, приведём:
            res = int(res)
        except Exception as e:
            # Дерево может быть некорректным, штрафуем (0)
            res = 0
        y_pred.append(res)
    y_pred = np.array(y_pred)
    y_true = np.array(gp_labels)
    acc = np.mean(y_pred == y_true)
    return acc,


def make_evolved_predict(expr, pset):
    """
    Возвращает функцию, которая принимает (span, main_style, given_area, block_spans)
    и применяет скомпилированное дерево expr.
    """
    func = gp.compile(expr=expr, pset=pset)

    def predict(span, main_style, given_area, block_spans):
        return func(span, main_style, given_area, block_spans)

    return predict
