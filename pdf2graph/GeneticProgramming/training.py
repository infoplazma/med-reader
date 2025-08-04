import json
import pickle
from deap import gp

from pdf2graph.GeneticProgramming.dataset_balancing import undersample_majority_class
from pdf2graph.GeneticProgramming.eval_func import make_evolved_predict
from pdf2graph.GeneticProgramming.preprocessing import preprocess_data, normalize_args_list
from pdf2graph.GeneticProgramming.registrations import pset
from pdf2graph.GeneticProgramming.training_func import run_evolution

NGEN = 2000
POP_SIZE = 50
SEED = 77
MUT_PB = 0.2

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
        {"pdf_path": "Easy Paediatrics.pdf",
         "samples": {
             33: ["Development", "20"],
             19: ["History and Examination", "6"],
             21: ["History and Examination", "8"],
             48: ["Genetic disorders", "35"],
             53: ["Genetics", "40"],
             5: []
         }
         }
    ]
}

gp_args_path = "./data/gp_args.json"
gp_labels_path = "./data/gp_labels.json"


# --- ФУНКЦИИ СОХРАНЕНИЯ/ЗАГРУЗКИ ---
def save_best_tree(tree, pkl_path="data/best_tree.pkl", txt_path="data/best_tree.txt"):
    with open(pkl_path, "wb") as f:
        pickle.dump(tree, f)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(str(tree))
    print(f"Лучший дерево сохранено в {pkl_path} и {txt_path}")


def load_best_tree(pkl_path="data/best_tree.pkl"):
    with open(pkl_path, "rb") as f:
        tree = pickle.load(f)
    print(f"Лучшее дерево загружено из {pkl_path}")
    return tree


# --- ЗАГРУЗКА ДАННЫХ ---
try:
    with open(gp_args_path, 'r', encoding='utf-8') as file:
        gp_args = json.load(file)
        print(f"Данные gp_args успешно загружены из {gp_args_path}")

    with open(gp_labels_path, 'r', encoding='utf-8') as file:
        gp_labels = json.load(file)
        print(f"Данные gp_labels успешно загружены из {gp_labels_path}")
except Exception as e:
    print(f"Ошибка при загрузке: {e}")
    gp_args, gp_labels = preprocess_data(INPUTS)
    gp_args, gp_labels = undersample_majority_class(gp_args, gp_labels)

gp_args = normalize_args_list(gp_args)

# --- ЭВОЛЮЦИЯ ---
print("=" * 80)
best_ind, logbook, hof = run_evolution(pset, gp_args, gp_labels, ngen=NGEN, pop_size=POP_SIZE, mutpb=MUT_PB, seed=SEED)
evolved_predict = make_evolved_predict(best_ind, pset)

# Проверка на одном из примеров:
pred = evolved_predict(*gp_args[0])
print("Предсказание для первого примера:", pred)

# --- СОХРАНЯЕМ ЛУЧШЕЕ ДЕРЕВО ---
save_best_tree(hof[0])

# --- ЗАГРУЖАЕМ ЛУЧШЕЕ ДЕРЕВО (ПРИМЕР) ---
best_tree = load_best_tree()
func = gp.compile(expr=best_tree, pset=pset)
# Используй: result = func(span, main_style, given_area, block_spans)
