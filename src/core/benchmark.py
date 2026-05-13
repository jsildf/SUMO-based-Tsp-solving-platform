"""
基准测试服务 - 提供完整的基准测试功能
"""

import os
import logging
import random
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional

from ..algorithms.base import TSPSolution
from ..benchmarks.performance_metrics import PerformanceCalculator
from ..benchmarks.visualizer import ResultVisualizer
from ..benchmarks.result_exporter import ResultExporter
from ..benchmarks.unified_exporter import UnifiedExporter, HistoryAnalyzer, NodeIntervalAnalyzer

logger = logging.getLogger(__name__)


class BenchmarkService:
    """基准测试服务"""

    def __init__(self, matrix_file: str = "distance_matrix.csv",
                 depot_id: str = "candidate_357"):
        self.matrix_file = matrix_file
        self.depot_id = depot_id

        logger.info(f"加载距离矩阵: {matrix_file}")
        self.df = pd.read_csv(matrix_file, index_col=0)
        self.node_ids = self.df.index.tolist()
        self.distance_matrix = self.df.values
        logger.info(f"矩阵加载完成: {self.n}x{self.n}")

        self.perf_calc = PerformanceCalculator()
        self.visualizer = ResultVisualizer()
        self.exporter = ResultExporter()
        self.unified_exporter = UnifiedExporter()
        self.history_analyzer = HistoryAnalyzer()
        self.interval_analyzer = NodeIntervalAnalyzer(interval_size=10)
        
        self.multi_node_results = {}

    @property
    def n(self):
        return len(self.node_ids)

    def node_id_to_index(self, node_id: str) -> int:
        return self.node_ids.index(node_id)

    def index_to_node_id(self, idx: int) -> str:
        return self.node_ids[idx]

    def generate_test_case(self, num_nodes: int = 20, seed: Optional[int] = None) -> Dict:
        """生成测试用例（包含仓库节点在索引0位置）"""
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        available = [nid for nid in self.node_ids if nid != self.depot_id]
        selected = random.sample(available, min(num_nodes, len(available)))

        node_ids_with_depot = [self.depot_id] + selected
        indices = [self.node_id_to_index(nid) for nid in node_ids_with_depot]
        sub_matrix = self.distance_matrix[np.ix_(indices, indices)]

        return {
            "node_ids": node_ids_with_depot,
            "indices": indices,
            "sub_matrix": sub_matrix,
            "seed": seed or random.randint(0, 999999),
            "num_nodes": len(node_ids_with_depot),
            "depot_id": self.depot_id
        }

    def run_single_algorithm(self, test_case: Dict, algorithm: str,
                            params: Optional[Dict] = None) -> TSPSolution:
        """运行单个算法"""
        from .tsp_solver import create_solver

        params = params or {}
        solver = create_solver(test_case["sub_matrix"], 0)

        if algorithm in ["nn", "nearest_neighbor"]:
            result = solver.solve_nn()
        elif algorithm in ["ga", "genetic"]:
            result = solver.solve_ga(**params)
        elif algorithm in ["sa", "simulated_annealing"]:
            result = solver.solve_sa(**params)
        elif algorithm in ["aco", "ant_colony"]:
            result = solver.solve_aco(**params)
        else:
            result = solver.solve_nn()

        return result

    def _solution_to_dict(self, result) -> Dict:
        """将TSPSolution转换为字典"""
        if isinstance(result, dict):
            return result
        if hasattr(result, 'to_dict'):
            return result.to_dict()
        if hasattr(result, 'algorithm'):
            return {
                "algorithm": result.algorithm,
                "path": list(result.path) if hasattr(result, 'path') else [],
                "total_distance": float(result.total_distance) if hasattr(result, 'total_distance') else 0,
                "compute_time": float(result.compute_time) if hasattr(result, 'compute_time') else 0,
                "iterations": int(result.iterations) if hasattr(result, 'iterations') else 0,
                "metrics": dict(result.metrics) if hasattr(result, 'metrics') else {}
            }
        return result

    def run_benchmark(self, test_case: Dict, algorithms: Optional[List[str]] = None,
                     num_runs: int = 1, params: Optional[Dict] = None) -> Dict:
        """运行基准测试"""
        algorithms = algorithms or ["nn", "ga", "sa", "aco"]
        params = params or {}

        all_results = {}
        all_routes = {}

        for algo in algorithms:
            algo_key = algo.lower()
            runs = []

            for run_idx in range(num_runs):
                result = self.run_single_algorithm(test_case, algo, params.get(algo))

                result_dict = self._solution_to_dict(result)

                original_order = [test_case["node_ids"][i] for i in result_dict.get("path", [])]
                # Add depot node
                if original_order and original_order[0] == self.depot_id and original_order[-1] != self.depot_id:
                    original_order.append(self.depot_id)
                runs.append({
                    "algorithm": result_dict.get("algorithm", algo),
                    "total_distance": result_dict.get("total_distance", 0),
                    "compute_time": result_dict.get("compute_time", 0),
                    "iterations": result_dict.get("iterations", 0),
                    "order": original_order,
                    "run_index": run_idx
                })

            all_results[algo_key] = runs
            if runs:
                all_routes[algo_key] = {
                    "algorithm": runs[0]["algorithm"],
                    "order": runs[0]["order"],
                    "total_distance": runs[0]["total_distance"]
                }

        comparison = self.perf_calc.calculate_comparison(all_results)

        routes_list = list(all_routes.values())
        best_route = min(routes_list, key=lambda x: x["total_distance"])

        return {
            "success": True,
            "test_case": {
                "num_nodes": test_case["num_nodes"],
                "seed": test_case["seed"]
            },
            "comparison": comparison,
            "routes": routes_list,
            "best": best_route,
            "num_runs": num_runs
        }

    def run_multi_node_benchmark(self, node_counts: List[int], algorithms: Optional[List[str]] = None,
                                  num_runs: int = 5, params: Optional[Dict] = None) -> Dict:
        """Run benchmark with multiple node counts"""
        algorithms = algorithms or ["nn", "ga", "sa", "aco"]
        params = params or {}
        
        all_results = {}
        
        for num_nodes in node_counts:
            logger.info(f"正在测试 {num_nodes} 个节点...")
            test_case = self.generate_test_case(num_nodes)
            result = self.run_benchmark(test_case, algorithms, num_runs, params)
            all_results[num_nodes] = result
        
        cross_analysis = self._analyze_cross_node_performance(all_results, algorithms)
        
        return {
            "success": True,
            "node_results": all_results,
            "cross_analysis": cross_analysis,
            "test_config": {
                "node_counts": node_counts,
                "algorithms": algorithms,
                "num_runs": num_runs
            },
            "timestamp": datetime.now().isoformat()
        }

    def _analyze_cross_node_performance(self, all_results: Dict, algorithms: List[str]) -> Dict:
        """分析跨节点数的性能表现"""
        analysis = {
            "by_algorithm": {},
            "by_node_count": {},
            "recommendations": {}
        }
        
        for algo in algorithms:
            algo_data = {
                "node_counts": [],
                "mean_distances": [],
                "mean_times": [],
                "stability_scores": [],
                "ranks": []
            }
            
            for num_nodes, result in sorted(all_results.items()):
                comparison = result.get("comparison", {}).get("comparison", {})
                if algo in comparison:
                    data = comparison[algo]
                    algo_data["node_counts"].append(num_nodes)
                    algo_data["mean_distances"].append(data.get("mean_distance", 0))
                    algo_data["mean_times"].append(data.get("mean_time", 0))
                    algo_data["stability_scores"].append(data.get("stability_score", 0))
                    algo_data["ranks"].append(data.get("rank", 0))
            
            if algo_data["node_counts"]:
                avg_rank = np.mean(algo_data["ranks"]) if algo_data["ranks"] else 0
                avg_stability = np.mean(algo_data["stability_scores"]) if algo_data["stability_scores"] else 0
                
                analysis["by_algorithm"][algo] = {
                    "avg_rank": round(avg_rank, 2),
                    "avg_stability": round(avg_stability, 4),
                    "performance_trend": self._calculate_trend(algo_data["node_counts"], algo_data["mean_distances"]),
                    "time_trend": self._calculate_trend(algo_data["node_counts"], algo_data["mean_times"]),
                    "details": algo_data
                }
        
        for num_nodes, result in sorted(all_results.items()):
            comparison = result.get("comparison", {})
            best_algo = comparison.get("best_algorithm", "N/A")
            ranked = comparison.get("ranked_algorithms", [])
            
            analysis["by_node_count"][num_nodes] = {
                "best_algorithm": best_algo,
                "ranking": ranked,
                "comparison": comparison.get("comparison", {})
            }
        
        analysis["recommendations"] = self._generate_recommendations(analysis)
        
        return analysis

    def _calculate_trend(self, x: List, y: List) -> str:
        """计算趋势"""
        if len(x) < 2 or len(y) < 2:
            return "insufficient_data"
        
        if all(y[i] <= y[i+1] for i in range(len(y)-1)):
            return "increasing"
        elif all(y[i] >= y[i+1] for i in range(len(y)-1)):
            return "decreasing"
        else:
            return "fluctuating"

    def _generate_recommendations(self, analysis: Dict) -> Dict:
        """生成算法推荐"""
        recommendations = {
            "small_nodes": {"range": "10-25", "recommended": [], "reason": ""},
            "medium_nodes": {"range": "25-40", "recommended": [], "reason": ""},
            "large_nodes": {"range": "40+", "recommended": [], "reason": ""}
        }
        
        by_node = analysis.get("by_node_count", {})
        
        small_best = {}
        medium_best = {}
        large_best = {}
        
        for num_nodes, data in by_node.items():
            best = data.get("best_algorithm", "")
            if num_nodes <= 25:
                small_best[best] = small_best.get(best, 0) + 1
            elif num_nodes <= 40:
                medium_best[best] = medium_best.get(best, 0) + 1
            else:
                large_best[best] = large_best.get(best, 0) + 1
        
        if small_best:
            best_algo = max(small_best.keys(), key=lambda k: small_best[k])
            recommendations["small_nodes"]["recommended"] = [best_algo]
            recommendations["small_nodes"]["reason"] = f"Won {small_best[best_algo]} out of {sum(small_best.values())} small-scale tests"
        
        if medium_best:
            best_algo = max(medium_best.keys(), key=lambda k: medium_best[k])
            recommendations["medium_nodes"]["recommended"] = [best_algo]
            recommendations["medium_nodes"]["reason"] = f"Won {medium_best[best_algo]} out of {sum(medium_best.values())} medium-scale tests"
        
        if large_best:
            best_algo = max(large_best.keys(), key=lambda k: large_best[k])
            recommendations["large_nodes"]["recommended"] = [best_algo]
            recommendations["large_nodes"]["reason"] = f"Won {large_best[best_algo]} out of {sum(large_best.values())} large-scale tests"
        
        return recommendations

    def export_results(self, benchmark_result: Dict, formats: Optional[List[str]] = None) -> Dict:
        """Export results"""
        formats = formats or ["json", "csv", "text"]

        comparison = benchmark_result.get("comparison", {})
        routes = benchmark_result.get("routes", [])
        test_info = benchmark_result.get("test_case", {})

        results = {}

        if "json" in formats:
            results["json"] = self.exporter.export_json({
                "benchmark_result": benchmark_result,
                "export_time": datetime.now().isoformat()
            })

        if "csv" in formats:
            results["csv_comparison"] = self.exporter.export_csv(comparison)
            results["csv_path"] = self.exporter.export_path_csv(routes)
            results["csv_performance"] = self.exporter.export_performance_csv(comparison)

        if "text" in formats:
            results["text_report"] = self.exporter.export_text_report(comparison, test_info)

        return results

    def export_multi_node_results(self, multi_result: Dict, formats: Optional[List[str]] = None) -> Dict:
        """Export multi-node test results"""
        formats = formats or ["json", "csv", "text"]
        results = {}
        
        if "json" in formats:
            results["json"] = self.exporter.export_json({
                "multi_node_benchmark": multi_result,
                "export_time": datetime.now().isoformat()
            })
        
        if "csv" in formats:
            results["csv_cross_analysis"] = self.exporter.export_cross_analysis_csv(
                multi_result.get("cross_analysis", {})
            )
            results["csv_by_node"] = self.exporter.export_by_node_csv(
                multi_result.get("node_results", {})
            )
        
        if "text" in formats:
            results["text_report"] = self.exporter.export_multi_node_report(multi_result)
        
        return results

    def generate_summary(self, benchmark_result: Dict) -> str:
        """生成文本摘要"""
        comparison = benchmark_result.get("comparison", {})
        return self.perf_calc.generate_summary(comparison)

    def export_unified(self, result: Dict, formats: Optional[List[str]] = None) -> Dict:
        """
        统一导出方法 - 支持单节点和多节点结果
        
        Args:
            result: 基准测试结果（单节点或多节点）
            formats: 导出格式列表 ['json', 'csv', 'text']
        
        Returns:
            导出文件路径字典
        """
        return self.unified_exporter.export_unified(result, formats)

    def analyze_history_by_interval(self) -> Dict:
        """
        按节点区间分析历史数据
        
        Returns:
            历史数据分析结果
        """
        return self.history_analyzer.analyze_by_interval()

    def generate_history_report(self, analysis: Dict) -> str:
        """
        生成历史分析报告
        
        Args:
            analysis: 历史分析结果
        
        Returns:
            报告文本
        """
        return self.history_analyzer.generate_history_report(analysis)

    def get_interval_analysis(self, result: Dict) -> Dict:
        """
        获取结果的节点区间分析
        
        Args:
            result: 基准测试结果
        
        Returns:
            区间分析结果
        """
        interval_grouped = self.interval_analyzer.group_by_interval(result)
        interval_stats = {}
        
        for interval_key, data in interval_grouped.items():
            interval_stats[interval_key] = self.interval_analyzer.calculate_interval_statistics(data)
        
        return {
            'interval_grouped': interval_grouped,
            'interval_statistics': interval_stats,
            'interval_size': self.interval_analyzer.interval_size
        }


def create_benchmark_service(matrix_file: str = None,
                           depot_id: str = "candidate_357") -> BenchmarkService:
    """创建基准测试服务实例"""
    if matrix_file is None:
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        matrix_file = os.path.join(project_root, "data", "matrices", "distance_matrix.csv")
    return BenchmarkService(matrix_file, depot_id)
