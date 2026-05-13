"""
Simulated Annealing (SA) 算法 for TSP
"""

import numpy as np
import random
import math
import time
from typing import List, Tuple, Dict

from .base import BaseSolver, TSPSolution, register_solver


@register_solver("simulated_annealing", "Simulated Annealing + 2-opt")
class SimulatedAnnealingSolver(BaseSolver):
    """
    Simulated Annealing 算法求解TSP
    """

    def __init__(self, distance_matrix: np.ndarray, depot_index: int = 0,
                 initial_temp: float = 5000.0,
                 final_temp: float = 1.0,
                 cooling_rate: float = 0.995,
                 iterations_per_temp: int = 50,
                 max_no_improve: int = 200):
        super().__init__(distance_matrix, depot_index)
        self.initial_temp = initial_temp
        self.final_temp = final_temp
        self.cooling_rate = cooling_rate
        self.iterations_per_temp = iterations_per_temp
        self.max_no_improve = max_no_improve

    def _create_initial_solution(self) -> List[int]:
        """创建初始解：使用最近邻启发式"""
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

        return path

    def _get_neighbor(self, path: List[int]) -> List[int]:
        """生成邻居解：2-opt交换"""
        new_path = path[:]
        i, j = sorted(random.sample(range(len(path)), 2))
        new_path[i:j+1] = new_path[i:j+1][::-1]
        return new_path

    def _acceptance_probability(self, current_dist: float, new_dist: float,
                                temperature: float) -> float:
        """计算接受概率"""
        if new_dist < current_dist:
            return 1.0

        delta = new_dist - current_dist
        return math.exp(-delta / temperature)

    def solve(self) -> TSPSolution:
        start_time = time.time()

        current_path = self._create_initial_solution()
        current_dist = self._calc_total_distance(current_path)

        current_path, current_dist = self._two_opt(current_path)
        current_dist = self._calc_total_distance(current_path)

        best_path = current_path[:]
        best_dist = current_dist

        temperature = self.initial_temp
        no_improve_count = 0
        total_iterations = 0

        while temperature > self.final_temp and no_improve_count < self.max_no_improve:
            for _ in range(self.iterations_per_temp):
                new_path = self._get_neighbor(current_path)
                new_dist = self._calc_total_distance(new_path)

                if self._acceptance_probability(current_dist, new_dist, temperature) > random.random():
                    current_path = new_path
                    current_dist = new_dist

                    if new_dist < best_dist:
                        best_path = new_path[:]
                        best_dist = new_dist
                        no_improve_count = 0
                    else:
                        no_improve_count += 1

                total_iterations += 1

            temperature *= self.cooling_rate

        final_path, final_dist = self._two_opt(best_path)
        final_dist = self._calc_total_distance(final_path)

        if final_path[0] != self.depot_index:
            depot_pos = final_path.index(self.depot_index)
            final_path = final_path[depot_pos:] + final_path[:depot_pos]

        final_path.append(self.depot_index)

        compute_time = time.time() - start_time

        return TSPSolution(
            algorithm="Simulated Annealing + 2-opt",
            path=final_path,
            total_distance=final_dist,
            compute_time=compute_time,
            iterations=total_iterations,
            metrics={
                "initial_temp": self.initial_temp,
                "final_temp": temperature,
                "cooling_rate": self.cooling_rate,
                "no_improve_count": no_improve_count
            }
        )
