"""
TSP求解器 - 多种算法实现和比较
整合了: NN, GA, SA, ACO
"""

import numpy as np
import random
import time
from typing import Dict, List, Tuple, Optional

from ..algorithms.base import BaseSolver, TSPSolution, AlgorithmRegistry
from ..algorithms.simulated_annealing import SimulatedAnnealingSolver
from ..algorithms.aco import AntColonySolver


class NearestNeighborSolver(BaseSolver):
    name = "nearest_neighbor"
    description = "Nearest Neighbor + 2-opt"

    def solve(self) -> TSPSolution:
        start_time = time.time()

        visited = [False] * self.n
        path = [self.depot_index]
        visited[self.depot_index] = True
        current = self.depot_index

        for _ in range(self.n - 1):
            nearest = None
            min_dist = float('inf')

            for j in range(self.n):
                if not visited[j] and j != current:
                    dist = self.distance_matrix[current, j]
                    if dist < min_dist:
                        min_dist = dist
                        nearest = j

            if nearest is not None:
                path.append(nearest)
                visited[nearest] = True
                current = nearest

        path.append(self.depot_index)

        total_distance = self._calc_distance(path)
        path, total_distance = self._two_opt(path, total_distance)

        compute_time = time.time() - start_time

        return TSPSolution(
            algorithm="Nearest Neighbor + 2-opt",
            path=path,
            total_distance=total_distance,
            compute_time=compute_time,
            iterations=1,
            metrics={"optimization": "2-opt applied"}
        )

    def _calc_distance(self, path: List[int]) -> float:
        return sum(self.distance_matrix[path[i], path[i+1]] for i in range(len(path)-1))

    def _two_opt(self, path: List[int], current_dist: float) -> Tuple[List[int], float]:
        improved = True
        best_path = path[:]
        best_dist = current_dist

        while improved:
            improved = False
            for i in range(1, len(best_path) - 2):
                for j in range(i + 1, len(best_path) - 1):
                    new_path = best_path[:i] + best_path[i:j+1][::-1] + best_path[j+1:]
                    new_dist = self._calc_distance(new_path)
                    if new_dist < best_dist - 1e-6:
                        best_path = new_path
                        best_dist = new_dist
                        improved = True

        return best_path, best_dist


class GeneticAlgorithmSolver(BaseSolver):
    name = "genetic"
    description = "Genetic Algorithm + 2-opt"

    def __init__(self, distance_matrix: np.ndarray, depot_index: int = 0,
                 population_size: int = 50, max_generations: int = 100,
                 crossover_rate: float = 0.85, mutation_rate: float = 0.15,
                 elite_size: int = 3, tournament_size: int = 5):
        super().__init__(distance_matrix, depot_index)
        self.pop_size = population_size
        self.max_gen = max_generations
        self.cx_rate = crossover_rate
        self.mut_rate = mutation_rate
        self.elite_size = elite_size
        self.tourney_size = tournament_size

    def solve(self) -> TSPSolution:
        start_time = time.time()

        nodes = [i for i in range(self.n) if i != self.depot_index]
        actual_n = len(nodes) + 1

        indices = [self.depot_index] + nodes
        sub_matrix = self.distance_matrix[np.ix_(indices, indices)]
        actual_depot = 0
        sub_nodes = list(range(1, actual_n))

        def fitness(path):
            d = sum(sub_matrix[path[i], path[i+1]] for i in range(len(path)-1))
            d += sub_matrix[path[-1], actual_depot]
            return d

        def two_opt_only(path):
            improved = True
            best_path = path[:]
            while improved:
                improved = False
                for i in range(1, len(best_path) - 1):
                    for j in range(i + 1, len(best_path)):
                        new_path = best_path[:i] + best_path[i:j][::-1] + best_path[j:]
                        new_dist = fitness(new_path)
                        if new_dist < fitness(best_path) - 1e-6:
                            best_path = new_path
                            improved = True
            return best_path

        population = []
        population.append(two_opt_only([actual_depot] + sub_nodes))
        for _ in range(self.pop_size - 1):
            pop = [actual_depot] + random.sample(sub_nodes, len(sub_nodes))
            population.append(pop)

        best = None
        best_fitness = float('inf')
        no_improve_count = 0

        for gen in range(self.max_gen):
            fitnesses = [fitness(p) for p in population]
            sorted_pop = [p for _, p in sorted(zip(fitnesses, population))]

            current_best = fitnesses[population.index(sorted_pop[0])]
            if current_best < best_fitness:
                best_fitness = current_best
                best = sorted_pop[0][:]
                no_improve_count = 0
            else:
                no_improve_count += 1

            if no_improve_count > 15:
                break

            new_pop = sorted_pop[:self.elite_size]

            while len(new_pop) < self.pop_size:
                p1 = self._tournament_select(population, fitnesses)
                p2 = self._tournament_select(population, fitnesses)

                if random.random() < self.cx_rate:
                    child = self._ox_crossover(p1, p2, actual_depot)
                else:
                    child = p1[:]

                if random.random() < self.mut_rate:
                    child = self._mutate(child)

                new_pop.append(child)

            population = new_pop

            if gen % 20 == 0 and len(population[0]) > 5:
                population[0] = two_opt_only(population[0])

        path = best[:]
        total_distance = fitness(path)

        path = two_opt_only(path)
        total_distance = fitness(path)

        path.append(actual_depot)

        compute_time = time.time() - start_time

        return TSPSolution(
            algorithm="Genetic Algorithm + 2-opt",
            path=path,
            total_distance=total_distance,
            compute_time=compute_time,
            iterations=gen + 1,
            metrics={"generations": gen + 1, "best_fitness": best_fitness}
        )

    def _tournament_select(self, pop, fitnesses):
        idxs = random.sample(range(len(pop)), min(self.tourney_size, len(pop)))
        best = min(idxs, key=lambda i: fitnesses[i])
        return pop[best]

    def _calc_distance(self, path):
        nodes = [i for i in range(self.n) if i != self.depot_index]
        indices = [self.depot_index] + nodes
        sub_matrix = self.distance_matrix[np.ix_(indices, indices)]
        d = sum(sub_matrix[path[i], path[i+1]] for i in range(len(path)-1))
        d += sub_matrix[path[-1], path[0]]
        return d

    def _ox_crossover(self, p1, p2, depot):
        size = len(p1)
        start, end = sorted(random.sample(range(size), 2))

        child = [None] * size
        child[start:end+1] = p1[start:end+1]

        remaining = [g for g in p2 if g not in child[start:end+1]]
        if not remaining:
            remaining = [g for g in p2]

        idx = 0
        for i in list(range(start)) + list(range(end+1, size)):
            if child[i] is None and idx < len(remaining):
                child[i] = remaining[idx]
                idx += 1

        for i in range(size):
            if child[i] is None:
                child[i] = p2[i]

        return child

    def _mutate(self, path):
        if len(path) > 2:
            i, j = random.sample(range(1, len(path)), 2)
            path[i], path[j] = path[j], path[i]
        return path


class TSPSolver:
    ALGORITHMS = ["nearest_neighbor", "genetic", "simulated_annealing", "ant_colony", "all", "compare"]

    def __init__(self, distance_matrix: np.ndarray, depot_index: int = 0):
        self.distance_matrix = distance_matrix
        self.depot_index = depot_index

    def solve_nn(self) -> TSPSolution:
        return NearestNeighborSolver(self.distance_matrix, self.depot_index).solve()

    def solve_ga(self, **kwargs) -> TSPSolution:
        return GeneticAlgorithmSolver(self.distance_matrix, self.depot_index, **kwargs).solve()

    def solve_sa(self, **kwargs) -> TSPSolution:
        return SimulatedAnnealingSolver(self.distance_matrix, self.depot_index, **kwargs).solve()

    def solve_aco(self, **kwargs) -> TSPSolution:
        return AntColonySolver(self.distance_matrix, self.depot_index, **kwargs).solve()

    def solve(self, algorithm: str = "all", **kwargs) -> Dict:
        algorithm = algorithm.lower()

        if algorithm == "nearest_neighbor" or algorithm == "nn":
            return {"result": self.solve_nn()}
        elif algorithm == "genetic" or algorithm == "ga":
            return {"result": self.solve_ga(**kwargs)}
        elif algorithm == "simulated_annealing" or algorithm == "sa":
            return {"result": self.solve_sa(**kwargs)}
        elif algorithm == "ant_colony" or algorithm == "aco":
            return {"result": self.solve_aco(**kwargs)}
        elif algorithm == "all" or algorithm == "compare":
            return self.solve_and_compare_all()
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}. Available: {self.ALGORITHMS}")

    def solve_and_compare_all(self, ga_params: Dict = None, sa_params: Dict = None, aco_params: Dict = None) -> Dict:
        ga_params = ga_params or {}
        sa_params = sa_params or {}
        aco_params = aco_params or {}

        nn_sol = self.solve_nn()
        ga_sol = self.solve_ga(**ga_params)
        sa_sol = self.solve_sa(**sa_params)
        aco_sol = self.solve_aco(**aco_params)

        solutions = {
            "nearest_neighbor": nn_sol,
            "genetic": ga_sol,
            "simulated_annealing": sa_sol,
            "ant_colony": aco_sol
        }

        best_algo = min(solutions.keys(), key=lambda k: solutions[k].total_distance)
        best_sol = solutions[best_algo]

        results = {}
        for name, sol in solutions.items():
            improvement = 0
            if sol.total_distance > 0:
                improvement = ((best_sol.total_distance - sol.total_distance) / sol.total_distance * 100)
            results[name] = {
                "algorithm": sol.algorithm,
                "total_distance": round(sol.total_distance, 2),
                "compute_time": round(sol.compute_time, 4),
                "iterations": sol.iterations,
                "metrics": sol.metrics
            }

        return {
            "winner": best_sol.algorithm,
            "winner_algo": best_algo,
            "improvement_percentage": round(improvement, 2),
            "algorithms": results,
            "best": {
                "algorithm": best_sol.algorithm,
                "total_distance": round(best_sol.total_distance, 2),
                "compute_time": round(best_sol.compute_time, 4),
                "iterations": best_sol.iterations
            },
            "solutions": solutions
        }

    def solve_and_compare(self, ga_params: Dict = None) -> Dict:
        ga_params = ga_params or {}

        nn_sol = self.solve_nn()
        ga_sol = self.solve_ga(**ga_params)

        if ga_sol.total_distance < nn_sol.total_distance:
            winner = "Genetic Algorithm + 2-opt"
            improvement = ((nn_sol.total_distance - ga_sol.total_distance) / nn_sol.total_distance * 100) if nn_sol.total_distance > 0 else 0
        else:
            winner = "Nearest Neighbor + 2-opt"
            improvement = ((ga_sol.total_distance - nn_sol.total_distance) / ga_sol.total_distance * 100) if ga_sol.total_distance > 0 else 0

        return {
            "winner": winner,
            "improvement_percentage": round(improvement, 2),
            "nn_solution": nn_sol,
            "ga_solution": ga_sol
        }


def create_solver(distance_matrix: np.ndarray, depot_index: int = 0) -> TSPSolver:
    return TSPSolver(distance_matrix, depot_index)


AlgorithmRegistry.register(NearestNeighborSolver, "nearest_neighbor", "Nearest Neighbor + 2-opt")
AlgorithmRegistry.register(GeneticAlgorithmSolver, "genetic", "Genetic Algorithm + 2-opt")
AlgorithmRegistry.register(SimulatedAnnealingSolver, "simulated_annealing", "Simulated Annealing + 2-opt")
AlgorithmRegistry.register(AntColonySolver, "ant_colony", "Ant Colony Optimization + 2-opt")
