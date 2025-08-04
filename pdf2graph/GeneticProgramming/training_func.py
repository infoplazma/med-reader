import random
import numpy as np
from deap import base, creator, gp, tools, algorithms
from pdf2graph.GeneticProgramming.eval_func import eval_individual


def run_evolution(pset, gp_args, gp_labels, ngen=20, pop_size=50, cxpb=0.5, mutpb=0.2, seed=42):
    """
    Запускает эволюцию для поиска дерева на примитивном наборе.
    :param pset: твой PrimitiveSetTyped
    :param gp_args: входные данные (X)
    :param gp_labels: метки (y)
    :param ngen: число поколений
    :param pop_size: размер популяции
    :param cxpb: вероятность кроссовера
    :param mutpb: вероятность мутации
    :param seed: random seed
    :return: best_ind, logbook, halloffame
    """
    random.seed(seed)
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))  # accuracy ↑
    creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMax)

    toolbox = base.Toolbox()
    toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=3)
    toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.expr)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    toolbox.register("select", tools.selTournament, tournsize=3)
    toolbox.register("mate", gp.cxOnePoint)
    toolbox.register("expr_mut", gp.genFull, min_=0, max_=10)
    toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset)

    # Оценка индивидуумов
    toolbox.register("evaluate", eval_individual, pset=pset, gp_args=gp_args, gp_labels=gp_labels)

    population = toolbox.population(n=pop_size)
    hof = tools.HallOfFame(1)  # топ-1 индивидуум

    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("max", np.max)
    stats.register("min", np.min)

    population, logbook = algorithms.eaSimple(
        population, toolbox, cxpb=cxpb, mutpb=mutpb,
        ngen=ngen, stats=stats, halloffame=hof, verbose=True
    )

    best_ind = hof[0]
    print("Лучший accuracy:", best_ind.fitness.values[0])
    print("Лучшее дерево:")
    print(best_ind)
    return best_ind, logbook, hof
