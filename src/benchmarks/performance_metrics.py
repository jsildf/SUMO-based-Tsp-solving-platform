"""
性能指标计算模块
"""

import numpy as np
import time
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict


@dataclass
class PerformanceMetrics:
    algorithm: str
    total_distance: float
    compute_time: float
    iterations: int
    distance_std: float = 0.0
    time_std: float = 0.0
    stability_score: float = 0.0
    convergence_rate: float = 0.0
    optimality_gap: float = 0.0

    def to_dict(self) -> Dict:
        return asdict(self)


class PerformanceCalculator:
    """性能指标计算器"""

    def __init__(self, best_known_distance: Optional[float] = None):
        self.best_known_distance = best_known_distance

    def _get_value(self, obj, attr, default):
        """安全获取属性值"""
        if isinstance(obj, dict):
            return obj.get(attr, default)
        if hasattr(obj, attr):
            return getattr(obj, attr)
        return default

    def calculate_single_run(self, solution) -> PerformanceMetrics:
        """计算单次运行的性能指标"""
        algorithm = self._get_value(solution, 'algorithm', 'Unknown')
        total_distance = float(self._get_value(solution, 'total_distance', 0))
        compute_time = float(self._get_value(solution, 'compute_time', 0))
        iterations = int(self._get_value(solution, 'iterations', 0))

        return PerformanceMetrics(
            algorithm=algorithm,
            total_distance=total_distance,
            compute_time=compute_time,
            iterations=iterations
        )

    def calculate_multiple_runs(self, solutions: List, algorithm_name: str = "") -> Dict:
        """计算多次运行的统计指标"""
        if not solutions:
            return {}

        distances = [self._get_value(s, 'total_distance', 0) for s in solutions]
        times = [self._get_value(s, 'time', 0) or self._get_value(s, 'compute_time', 0) for s in solutions]

        distances = [float(d) for d in distances if d is not None]
        times = [float(t) for t in times if t is not None]

        if not distances or not times:
            return {}

        mean_distance = np.mean(distances)
        std_distance = np.std(distances)
        mean_time = np.mean(times)
        std_time = np.std(times)

        min_distance = np.min(distances)
        max_distance = np.max(distances)

        stability = 1.0 - (std_distance / mean_distance) if mean_distance > 0 else 0.0

        optimality_gap = 0.0
        if self.best_known_distance and self.best_known_distance > 0:
            optimality_gap = ((mean_distance - self.best_known_distance) / self.best_known_distance) * 100

        best_run_idx = np.argmin(distances)
        best_distance = distances[best_run_idx]
        best_time = times[best_run_idx]

        algorithm = algorithm_name or (self._get_value(solutions[0], 'algorithm', 'Unknown') if solutions else "Unknown")

        return {
            "algorithm": algorithm,
            "mean_distance": round(mean_distance, 2),
            "std_distance": round(std_distance, 2),
            "min_distance": round(min_distance, 2),
            "max_distance": round(max_distance, 2),
            "mean_time": round(mean_time, 4),
            "std_time": round(std_time, 4),
            "stability_score": round(stability, 4),
            "optimality_gap": round(optimality_gap, 2),
            "best_run": {
                "distance": round(best_distance, 2),
                "time": round(best_time, 4),
                "index": int(best_run_idx)
            },
            "sample_count": len(solutions)
        }

    def calculate_comparison(self, all_results: Dict[str, List]) -> Dict:
        """计算多算法对比指标"""
        comparison = {}

        for algo_name, solutions in all_results.items():
            if solutions:
                comparison[algo_name] = self.calculate_multiple_runs(solutions, algo_name)

        if not comparison:
            return {}

        best_algo = min(comparison.keys(),
                       key=lambda k: comparison[k]["mean_distance"])

        ranked = sorted(comparison.keys(),
                       key=lambda k: comparison[k]["mean_distance"])

        for rank, algo in enumerate(ranked, 1):
            comparison[algo]["rank"] = rank
            if rank == 1:
                comparison[algo]["is_best"] = True
            else:
                best_mean = comparison[best_algo]["mean_distance"]
                curr_mean = comparison[algo]["mean_distance"]
                comparison[algo]["gap_to_best"] = round(
                    ((curr_mean - best_mean) / best_mean) * 100, 2
                ) if best_mean > 0 else 0

        return {
            "ranked_algorithms": ranked,
            "best_algorithm": best_algo,
            "comparison": comparison
        }

    def generate_summary(self, comparison_result: Dict) -> str:
        """生成性能对比摘要文本"""
        if not comparison_result:
            return "No comparison data available."

        lines = []
        lines.append("=" * 60)
        lines.append("Performance Comparison Summary")
        lines.append("=" * 60)

        best = comparison_result.get("best_algorithm", "N/A")
        lines.append(f"\nBest Algorithm: {best}")

        lines.append("\nRankings:")
        for algo, data in comparison_result.get("comparison", {}).items():
            rank = data.get("rank", "?")
            mean_dist = data.get("mean_distance", 0)
            stability = data.get("stability_score", 0)
            lines.append(f"  {rank}. {algo}: {mean_dist:.2f}m (stability: {stability:.2%})")

        lines.append("\n" + "=" * 60)
        return "\n".join(lines)
