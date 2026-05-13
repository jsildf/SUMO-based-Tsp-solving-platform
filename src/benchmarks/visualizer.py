"""
结果可视化模块
"""

import json
import os
from datetime import datetime
from typing import Dict, List, Optional
from pathlib import Path


class ResultVisualizer:
    """结果可视化器 - 生成对比图表数据"""

    def __init__(self, output_dir: str = "test_export"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

    def generate_bar_chart_data(self, comparison_result: Dict) -> Dict:
        """生成柱状图数据"""
        if not comparison_result or "comparison" not in comparison_result:
            return {}

        algorithms = []
        distances = []
        times = []
        colors = []

        color_map = {
            "nearest_neighbor": [255, 255, 0, 255],
            "genetic": [0, 255, 0, 255],
            "simulated_annealing": [255, 0, 255, 255],
            "ant_colony": [0, 255, 255, 255]
        }

        for algo, data in comparison_result["comparison"].items():
            algorithms.append(data["algorithm"])
            distances.append(data["mean_distance"])
            times.append(data["mean_time"] * 1000)
            colors.append(color_map.get(algo, [255, 255, 255, 255]))

        return {
            "type": "bar_chart",
            "title": "Algorithm Distance Comparison",
            "x_label": "Algorithm",
            "y_label": "Distance (m)",
            "labels": algorithms,
            "datasets": [
                {
                    "label": "Mean Distance",
                    "data": distances,
                    "colors": [[c/255 for c in color] for color in colors]
                }
            ]
        }

    def generate_radar_chart_data(self, comparison_result: Dict) -> Dict:
        """生成雷达图数据 - 多维度对比"""
        if not comparison_result or "comparison" not in comparison_result:
            return {}

        metrics = ["Mean Distance", "Stability", "Speed", "Consistency"]
        categories = []

        for algo, data in comparison_result["comparison"].items():
            categories.append({
                "algorithm": data["algorithm"],
                "values": [
                    100 - min(data["mean_distance"] / 10, 100),
                    data["stability_score"] * 100,
                    max(0, 100 - data["mean_time"] * 100),
                    max(0, 100 - data["std_distance"])
                ]
            })

        return {
            "type": "radar_chart",
            "title": "Multi-Dimensional Algorithm Comparison",
            "metrics": metrics,
            "categories": categories
        }

    def generate_comparison_table(self, comparison_result: Dict) -> str:
        """生成对比表格文本"""
        if not comparison_result or "comparison" not in comparison_result:
            return "No data available."

        lines = []
        lines.append("\n" + "=" * 100)
        lines.append("ALGORITHM COMPARISON RESULTS".center(100))
        lines.append("=" * 100)

        header = f"{'Rank':<6}{'Algorithm':<30}{'Distance(m)':<15}{'Time(ms)':<12}{'Stability':<12}{'Gap%':<10}"
        lines.append(header)
        lines.append("-" * 100)

        for algo, data in comparison_result["comparison"].items():
            rank = data.get("rank", "?")
            name = data["algorithm"][:28]
            dist = data["mean_distance"]
            time_ms = data["mean_time"] * 1000
            stab = data["stability_score"]
            gap = data.get("gap_to_best", 0)

            lines.append(f"{rank:<6}{name:<30}{dist:<15.2f}{time_ms:<12.2f}{stab:<12.2%}{gap:<10.2f}")

        lines.append("=" * 100)

        best = comparison_result.get("best_algorithm", "N/A")
        lines.append(f"\nBest Overall: {best}")

        return "\n".join(lines)

    def generate_convergence_data(self, history: List[float]) -> Dict:
        """生成收敛曲线数据"""
        if not history:
            return {}

        return {
            "type": "line_chart",
            "title": "Convergence Curve",
            "x_label": "Iteration",
            "y_label": "Best Distance (m)",
            "data": history,
            "labels": list(range(len(history)))
        }

    def export_chart_data(self, data: Dict, filename: str) -> str:
        """导出图表数据为JSON"""
        filepath = self.output_dir / f"{filename}.json"
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        return str(filepath)
