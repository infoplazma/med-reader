from functools import partial
from deap import gp
from pdf2graph.GeneticProgramming.primitives import *

pset = gp.PrimitiveSetTyped(
    "MAIN",
    [
        dict,  # span
        dict,  # main_style
        tuple,  # given_area (x0, y0, x1, y1)
        list  # block_spans
    ],
    int
)
pset.renameArguments(ARG0='span')
pset.renameArguments(ARG1='main_style')
pset.renameArguments(ARG2='given_area')
pset.renameArguments(ARG3='block_spans')

# Константы для сборки дерева
pset.addEphemeralConstant("span_arg", partial(dict), dict)
pset.addEphemeralConstant("main_style_arg", partial(dict), dict)
pset.addEphemeralConstant("given_area_arg", partial(tuple, [0.0, 0.0, 0.0, 0.0]), tuple)
pset.addEphemeralConstant("block_spans_arg", partial(list), list)

# Ветвление и логические
pset.addPrimitive(if_then_else, [bool, int, int], int)
pset.addPrimitive(if_then_else, [bool, bool, bool], bool)

pset.addPrimitive(logical_and, [bool, bool], bool)
pset.addPrimitive(logical_or, [bool, bool], bool)
pset.addPrimitive(logical_not, [bool], bool)

# Примитивы по координатам
pset.addPrimitive(is_near_top, [dict, tuple], bool)
pset.addPrimitive(is_near_bottom, [dict, tuple], bool)
pset.addPrimitive(is_near_left, [dict, tuple], bool)
pset.addPrimitive(is_near_right, [dict, tuple], bool)

# Примитивы по стилю
pset.addPrimitive(is_font_larger, [dict, dict], bool)
pset.addPrimitive(is_font_smaller, [dict, dict], bool)
pset.addPrimitive(is_font_differs, [dict, dict], bool)
pset.addPrimitive(is_color_differs, [dict, dict], bool)
pset.addPrimitive(is_bold, [dict], bool)

# Примитивы по тексту
pset.addPrimitive(contains_page_number, [dict], bool)
pset.addPrimitive(is_single_char, [dict], bool)
pset.addPrimitive(is_bullet_point, [dict], bool)
pset.addPrimitive(contains_keywords, [dict], bool)

# Групповые (по блоку)
pset.addPrimitive(block_is_footer, [list], bool)
pset.addPrimitive(block_contains_page_number, [list], bool)
pset.addPrimitive(block_contains_keyword, [list], bool)
pset.addPrimitive(block_count_spans, [list], int)
pset.addPrimitive(are_spans_on_one_vertical, [list], bool)
pset.addPrimitive(are_spans_on_one_horizontal, [list], bool)

pset.addPrimitive(identity_dict, [dict], dict)
pset.addPrimitive(identity_tuple, [tuple], tuple)
pset.addPrimitive(identity_list, [list], list)

# Терминалы
pset.addTerminal(1, int)
pset.addTerminal(0, int)
pset.addTerminal(True, bool)
pset.addTerminal(False, bool)
