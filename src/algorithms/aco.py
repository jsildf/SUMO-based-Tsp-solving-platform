"""
Ant Colony Optimization (ACO) 算法 for TSP
"""

import numpy as np
import random
import time
from typing import List, Tuple, Dict

from .base import BaseSolver, TSPSolution, register_solver


@register_solver("ant_colony", "Ant Colony Optimization + 2-opt")
class AntColonySolver(BaseSolver):
    """
    蚁群优化算法求解TSP
    """

    def __init__(self, distance_matrix: np.ndarray, depot_index: int = 0,
                 n_ants: int = 10,
                 n_iterations: int = 80,
                 alpha: float = 1.0,
                 beta: float = 2.0,
                 rho: float = 0.5,
                 q0: float = 0.5,
                 pheromone_deposit: float = 100.0):
        super().__init__(distance_matrix, depot_index)
        self.n_ants = n_ants
        self.n_iterations = n_iterations
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.q0 = q0
        self.pheromone_deposit = pheromone_deposit

        self.n = len(distance_matrix)

        self.pheromone = np.ones((self.n, self.n))
        
        self.distance = np.where(np.isinf(distance_matrix), 1e10, distance_matrix)
        self.distance = np.where(np.isnan(self.distance), 1e10, self.distance)

        max_val = np.max(self.distance[self.distance < 1e10]) if np.any(self.distance < 1e10) else 1.0
        if max_val > 0:
            self.heuristic = max_val / (self.distance + 1e-10)
        else:
            self.heuristic = np.ones((self.n, self.n))
        
        self.heuristic = np.where(np.isinf(self.heuristic), 0.0, self.heuristic)
        self.heuristic = np.where(np.isnan(self.heuristic), 0.0, self.heuristic)

    def _build_solution(self, ant_id: int) -> Tuple[List[int], float]:
        """构建单个蚂蚁的解"""
        visited = [False] * self.n
        path = [self.depot_index]
        visited[self.depot_index] = True

        current = self.depot_index

        while len(path) < self.n:
            unvisited = [j for j in range(self.n) if not visited[j]]

            if not unvisited:
                break

            probs = np.zeros(len(unvisited))

            for idx, j in enumerate(unvisited):
                if self.distance[current, j] < 1e-10:
                    tau = 1e-10
                else:
                    tau = self.pheromone[current, j] ** self.alpha
                eta = self.heuristic[current, j] ** self.beta
                probs[idx] = tau * eta

            probs_sum = np.sum(probs)
            if probs_sum > 0:
                probs = probs / probs_sum
            else:
                probs = np.ones(len(unvisited)) / len(unvisited)

            if random.random() < self.q0:
                best_idx = np.argmax(probs)
            else:
                best_idx = random.choices(range(len(unvisited)), weights=probs)[0]

            next_node = unvisited[best_idx]
            path.append(next_node)
            visited[next_node] = True
            current = next_node

        return path

    def _calculate_distance(self, path: List[int]) -> float:
        """计算路径总距离"""
        total = 0.0
        for i in range(len(path) - 1):
            total += self.distance[path[i], path[i+1]]
        total += self.distance[path[-1], path[0]]
        return total

    def _update_pheromone(self, solutions: List[Tuple[List[int], float]]):
        """更新信息素"""
        self.pheromone *= (1.0 - self.rho)

        for path, distance in solutions:
            if distance < 1e-10:
                continue

            deposit = self.pheromone_deposit / distance

            for i in range(len(path) - 1):
                self.pheromone[path[i], path[i+1]] += deposit
                self.pheromone[path[i+1], path[i]] += deposit

            self.pheromone[path[-1], path[0]] += deposit
            self.pheromone[path[0], path[-1]] += deposit

    def solve(self) -> TSPSolution:
        start_time = time.time()

        best_path = None
        best_distance = float('inf')

        solutions_history = []

        for iteration in range(self.n_iterations):
            solutions = []

            for ant in range(self.n_ants):
                path = self._build_solution(ant)
                distance = self._calculate_distance(path)

                if distance < best_distance:
                    best_distance = distance
                    best_path = path[:]

                solutions.append((path, distance))

            self._update_pheromone(solutions)
            solutions_history.append((best_path[:], best_distance))

            if iteration % 50 == 0:
                print(f"  [ACO] Iteration {iteration}, Best distance: {best_distance:.2f}")

        if best_path is not None:
            best_path, final_dist = self._two_opt(best_path)
            final_dist = self._calc_total_distance(best_path)
        else:
            best_path = list(range(self.n))
            final_dist = self._calc_total_distance(best_path)

        best_path.append(self.depot_index)

        compute_time = time.time() - start_time

        return TSPSolution(
            algorithm="Ant Colony Optimization + 2-opt",
            path=best_path,
            total_distance=final_dist,
            compute_time=compute_time,
            iterations=self.n_iterations * self.n_ants,
            metrics={
                "n_ants": self.n_ants,
                "n_iterations": self.n_iterations,
                "alpha": self.alpha,
                "beta": self.beta,
                "rho": self.rho,
                "best_before_2opt": best_distance
            }
        )
