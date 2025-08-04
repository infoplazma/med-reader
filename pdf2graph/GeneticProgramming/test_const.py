from deap import gp, base, creator, tools
from functools import partial
from typing import Dict, Any, Tuple, List

THRESHOLD = 40  # порог близости к краю


def if_then_else(condition: bool, out1: Any, out2: Any) -> Any:
    """Ветвление: если condition True, вернуть out1, иначе out2."""
    return out1 if condition else out2


# --- Геометрия на странице ---
def is_near_top(span: Dict, area: Tuple[float, float, float, float], threshold=THRESHOLD) -> bool:
    """Спан близко к верхнему краю (y_top ~ y0)?"""
    y_top = span["bbox"][1]
    y0 = area[1]
    return abs(y_top - y0) < threshold


def is_bold(span: Dict) -> bool:
    """Шрифт спана жирный?"""
    font = span['font'].lower()
    return "bold" in font or "black" in font


# ==== Primitive Set Typed ====
pset = gp.PrimitiveSetTyped(
    "MAIN",
    [dict, dict, tuple, list],  # [span, main_style, given_area, block_spans]
    int
)
pset.renameArguments(ARG0='span')
pset.renameArguments(ARG1='main_style')
pset.renameArguments(ARG2='given_area')
pset.renameArguments(ARG3='block_spans')

# Ephemeral constants (safe: partial, not lambda)
pset.addEphemeralConstant("span_arg", partial(dict), dict)
pset.addEphemeralConstant("main_style_arg", partial(dict), dict)
pset.addEphemeralConstant("given_area_arg", partial(tuple, [0.0, 0.0, 0.0, 0.0]), tuple)
pset.addEphemeralConstant("block_spans_arg", partial(list), list)

# ==== Примитивы ====
pset.addPrimitive(is_bold, [dict], bool)
pset.addPrimitive(is_near_top, [dict, tuple], bool)
pset.addPrimitive(if_then_else, [bool, int, int], int)


def identity_dict(x: dict) -> dict:
    return x


def identity_tuple(x: tuple) -> tuple:
    return x


def identity_list(x: list) -> list:
    return x


pset.addPrimitive(identity_dict, [dict], dict)
pset.addPrimitive(identity_tuple, [tuple], tuple)
pset.addPrimitive(identity_list, [list], list)


# ==== Терминалы ====
pset.addTerminal(1, int)
pset.addTerminal(0, int)
pset.addTerminal(True, bool)
pset.addTerminal(False, bool)
pset.addTerminal({}, dict)
pset.addTerminal({'font': 'Arial', 'bbox': [0, 0, 0, 0], 'size': 8.0}, dict)
pset.addTerminal((0.0, 0.0, 0.0, 0.0), tuple)
pset.addTerminal([], list)


# ==== GP/DEAP Setup ====
creator.create("FitnessMax", base.Fitness, weights=(1.0,))
creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMax)

toolbox = base.Toolbox()
toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=2)
toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.expr)

# ==== Пример генерации дерева ====
ind = toolbox.individual()
print("Сгенерированное дерево:")
print(ind)

# ==== Тестовый вызов дерева ====
func = gp.compile(expr=ind, pset=pset)

# Пример входных данных
span = {'font': 'Arial-Bold', 'bbox': [10, 10, 20, 30]}
main_style = {'font': 'Arial', 'size': 8.0}
given_area = (0.0, 0.0, 100.0, 100.0)
block_spans = [{'font': 'Arial', 'bbox': [10, 10, 20, 30]}]

try:
    result = func(span, main_style, given_area, block_spans)
    print("Результат вызова дерева:", result)
except Exception as e:
    print("Ошибка при вызове дерева:", e)
