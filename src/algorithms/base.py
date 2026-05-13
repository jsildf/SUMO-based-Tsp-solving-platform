"""
TSP算法基类 - 为所有TSP求解器提供统一接口
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple
import numpy as np
import time


class TSPSolution:
    """TSP求解结果"""
    def __init__(self, algorithm: str, path: List[int], total_distance: float,
                 compute_time: float, iterations: int = 0, metrics: Dict = None):
        self.algorithm = algorithm
        self.path = path
        self.total_distance = total_distance
        self.compute_time = compute_time
        self.iterations = iterations
        self.metrics = metrics or {}

    def to_dict(self) -> Dict:
        return {
            "algorithm": self.algorithm,
            "path": self.path,
            "total_distance": self.total_distance,
            "compute_time": self.compute_time,
            "iterations": self.iterations,
            "metrics": self.metrics
        }


class BaseSolver(ABC):
    """TSP算法基类"""

    name: str = "BaseSolver"
    description: str = "Base TSP solver"

    def __init__(self, distance_matrix: np.ndarray, depot_index: int = 0):
        self.distance_matrix = distance_matrix
        self.depot_index = depot_index
        self.n = len(distance_matrix)

    @abstractmethod
    def solve(self) -> TSPSolution:
        """执行TSP求解"""
        pass

    def _calc_distance(self, path: List[int]) -> float:
        """计算路径总距离"""
        return sum(self.distance_matrix[path[i], path[i+1]] for i in range(len(path)-1))

    def _calc_total_distance(self, path: List[int]) -> float:
        """计算包含起点的完整路径距离"""
        d = self._calc_distance(path)
        d += self.distance_matrix[path[-1], path[0]]
        return d

    def _two_opt(self, path: List[int]) -> Tuple[List[int], float]:
        """2-opt局部优化"""
        improved = True
        best_path = path[:]
        best_dist = self._calc_total_distance(best_path)

        while improved:
            improved = False
            for i in range(1, len(best_path) - 1):
                for j in range(i + 1, len(best_path)):
                    new_path = best_path[:i] + best_path[i:j][::-1] + best_path[j:]
                    new_dist = self._calc_total_distance(new_path)
                    if new_dist < best_dist - 1e-6:
                        best_path = new_path
                        best_dist = new_dist
                        improved = True

        return best_path, best_dist

    def get_info(self) -> Dict:
        """获取算法信息"""
        return {
            "name": self.name,
            "description": self.description
        }


class AlgorithmRegistry:
    """算法注册表"""
    _algorithms: Dict[str, type] = {}
    _algorithm_info: Dict[str, Dict] = {}

    @classmethod
    def register(cls, solver_class: type, name: str, description: str = ""):
        """注册算法"""
        if not issubclass(solver_class, BaseSolver):
            raise ValueError(f"{solver_class} must inherit from BaseSolver")

        cls._algorithms[name] = solver_class
        cls._algorithm_info[name] = {
            "name": name,
            "description": description,
            "class": solver_class
        }
        solver_class.name = name
        solver_class.description = description

    @classmethod
    def get_algorithm(cls, name: str) -> type:
        """获取算法类"""
        if name not in cls._algorithms:
            available = list(cls._algorithms.keys())
            raise ValueError(f"Unknown algorithm: {name}. Available: {available}")
        return cls._algorithms[name]

    @classmethod
    def list_algorithms(cls) -> List[str]:
        """列出所有已注册算法"""
        return list(cls._algorithms.keys())

    @classmethod
    def get_info(cls, name: str) -> Dict:
        """获取算法信息"""
        if name not in cls._algorithm_info:
            return {}
        info = cls._algorithm_info[name].copy()
        info.pop("class", None)
        return info

    @classmethod
    def create_solver(cls, name: str, distance_matrix: np.ndarray,
                      depot_index: int = 0, **kwargs) -> BaseSolver:
        """创建算法实例"""
        solver_class = cls.get_algorithm(name)
        return solver_class(distance_matrix, depot_index, **kwargs)


def register_solver(name: str, description: str = ""):
    """装饰器：注册算法"""
    def decorator(cls):
        AlgorithmRegistry.register(cls, name, description)
        return cls
    return decorator
