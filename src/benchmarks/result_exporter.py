"""
Result Export Module - Supports JSON/CSV/TXT Formats
"""

import json
import csv
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict


@dataclass
class BenchmarkReport:
    report_id: str
    timestamp: str
    test_case: Dict
    comparison_result: Dict
    best_algorithm: str
    total_runs: int

    def to_dict(self) -> Dict:
        return asdict(self)


class ResultExporter:
    """Result Exporter"""

    def __init__(self, output_dir: str = "test_export"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

    def _generate_report_id(self) -> str:
        return f"benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    def export_json(self, data: Dict, filename: Optional[str] = None) -> str:
        """Export to JSON format"""
        if filename is None:
            filename = f"{self._generate_report_id()}.json"

        filepath = self.output_dir / filename

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        return str(filepath)

    def export_csv(self, comparison_result: Dict, filename: Optional[str] = None) -> str:
        """Export to CSV format"""
        if filename is None:
            filename = f"{self._generate_report_id()}_comparison.csv"

        filepath = self.output_dir / filename

        if not comparison_result or "comparison" not in comparison_result:
            return ""

        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'Rank', 'Algorithm', 'Mean Distance', 'Std Distance',
                'Min Distance', 'Max Distance', 'Mean Time (s)', 'Std Time (s)',
                'Stability Score', 'Optimality Gap (%)', 'Gap to Best (%)'
            ])

            for algo, data in comparison_result["comparison"].items():
                writer.writerow([
                    data.get('rank', '?'),
                    data['algorithm'],
                    data.get('mean_distance', 0),
                    data.get('std_distance', 0),
                    data.get('min_distance', 0),
                    data.get('max_distance', 0),
                    data.get('mean_time', 0),
                    data.get('std_time', 0),
                    data.get('stability_score', 0),
                    data.get('optimality_gap', 0),
                    data.get('gap_to_best', 0)
                ])

        return str(filepath)

    def export_path_csv(self, routes: List[Dict], filename: Optional[str] = None) -> str:
        """Export route data to CSV"""
        if filename is None:
            filename = f"{self._generate_report_id()}_path.csv"

        filepath = self.output_dir / filename

        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Route ID', 'Algorithm', 'Node Order', 'Total Distance', 'Color'])

            for idx, route in enumerate(routes):
                writer.writerow([
                    idx + 1,
                    route.get('algorithm', 'Unknown'),
                    ' -> '.join(route.get('order', [])),
                    route.get('total_distance', 0),
                    str(route.get('color', []))
                ])

        return str(filepath)

    def export_performance_csv(self, comparison_result: Dict, filename: Optional[str] = None) -> str:
        """Export performance data to CSV"""
        if filename is None:
            filename = f"{self._generate_report_id()}_performance.csv"

        filepath = self.output_dir / filename

        if not comparison_result or "comparison" not in comparison_result:
            return ""

        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Metric', 'Value'])

            writer.writerow(['Best Algorithm', comparison_result.get('best_algorithm', 'N/A')])
            writer.writerow(['Timestamp', datetime.now().isoformat()])
            writer.writerow([])

            for algo, data in comparison_result["comparison"].items():
                writer.writerow([f"{algo} - Mean Distance", data.get('mean_distance', 0)])
                writer.writerow([f"{algo} - Std Distance", data.get('std_distance', 0)])
                writer.writerow([f"{algo} - Mean Time", data.get('mean_time', 0)])
                writer.writerow([f"{algo} - Stability", data.get('stability_score', 0)])
                writer.writerow([])

        return str(filepath)

    def export_text_report(self, comparison_result: Dict, test_info: Optional[Dict] = None,
                          filename: Optional[str] = None) -> str:
        """Export to text format report"""
        if filename is None:
            filename = f"{self._generate_report_id()}_report.txt"

        filepath = self.output_dir / filename

        lines = []
        lines.append("=" * 80)
        lines.append("TSP BENCHMARKING SYSTEM - PERFORMANCE REPORT".center(80))
        lines.append("=" * 80)
        lines.append(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        if test_info:
            lines.append("\n--- Test Configuration ---")
            for key, value in test_info.items():
                lines.append(f"  {key}: {value}")

        lines.append("\n--- Ranking ---")
        for algo, data in comparison_result.get("comparison", {}).items():
            rank = data.get("rank", "?")
            lines.append(f"  {rank}. {data['algorithm']}")
            lines.append(f"      Distance: {data.get('mean_distance', 0):.2f}m")
            lines.append(f"      Time: {data.get('mean_time', 0)*1000:.2f}ms")
            lines.append(f"      Stability: {data.get('stability_score', 0):.2%}")

            if data.get('gap_to_best'):
                lines.append(f"      Gap to Best: {data.get('gap_to_best', 0):.2f}%")

        lines.append("\n--- Summary ---")
        best = comparison_result.get("best_algorithm", "N/A")
        lines.append(f"  Recommended Algorithm: {best}")

        lines.append("\n" + "=" * 80)

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines))

        return str(filepath)

    def export_all(self, comparison_result: Dict, routes: List[Dict],
                   test_info: Optional[Dict] = None) -> Dict:
        """Export all formats"""
        report_id = self._generate_report_id()
        results = {
            "report_id": report_id,
            "timestamp": datetime.now().isoformat()
        }

        results["json_file"] = self.export_json({
            "report_id": report_id,
            "comparison": comparison_result,
            "routes": routes,
            "test_info": test_info
        })

        results["csv_comparison"] = self.export_csv(comparison_result)
        results["csv_path"] = self.export_path_csv(routes)
        results["csv_performance"] = self.export_performance_csv(comparison_result)
        results["text_report"] = self.export_text_report(comparison_result, test_info)

        return results

    def list_exports(self) -> List[str]:
        """List all exported files"""
        if not self.output_dir.exists():
            return []
        files = sorted(self.output_dir.glob("*"),
                      key=lambda x: x.stat().st_mtime,
                      reverse=True)
        return [str(f) for f in files[:20]]

    def export_cross_analysis_csv(self, cross_analysis: Dict, filename: Optional[str] = None) -> str:
        """Export cross-node analysis results to CSV"""
        if filename is None:
            filename = f"{self._generate_report_id()}_cross_analysis.csv"
        filepath = self.output_dir / filename

        lines = []
        lines.append("Cross-Node Algorithm Performance Analysis Report")
        lines.append("=" * 80)
        lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("")

        recommendations = cross_analysis.get("recommendations", {})
        lines.append("[Algorithm Recommendations]")
        lines.append("-" * 60)

        for size_name, rec in recommendations.items():
            range_str = rec.get("range", "N/A")
            recommended = rec.get("recommended", [])
            reason = rec.get("reason", "")
            lines.append(f"\n{size_name.upper()} (Nodes: {range_str})")
            if recommended:
                lines.append(f"  Recommended: {', '.join(recommended)}")
            if reason:
                lines.append(f"  Reason: {reason}")

        lines.append("\n\n[Algorithm Performance Details]")
        lines.append("-" * 60)

        by_algorithm = cross_analysis.get("by_algorithm", {})
        for algo, data in by_algorithm.items():
            lines.append(f"\nAlgorithm: {algo.upper()}")
            lines.append(f"  Average Rank: {data.get('avg_rank', 'N/A')}")
            lines.append(f"  Average Stability: {data.get('avg_stability', 'N/A')}")
            lines.append(f"  Distance Trend: {data.get('performance_trend', 'N/A')}")
            lines.append(f"  Time Trend: {data.get('time_trend', 'N/A')}")

            details = data.get("details", {})
            if details.get("node_counts"):
                lines.append("\n  Node Count | Avg Distance | Avg Time | Stability | Rank")
                lines.append("  " + "-" * 50)
                for i, nc in enumerate(details["node_counts"]):
                    dist = details["mean_distances"][i] if i < len(details["mean_distances"]) else "N/A"
                    time = details["mean_times"][i] if i < len(details["mean_times"]) else "N/A"
                    stab = details["stability_scores"][i] if i < len(details["stability_scores"]) else "N/A"
                    rank = details["ranks"][i] if i < len(details["ranks"]) else "N/A"
                    lines.append(f"  {nc:6} | {dist:8.2f} | {time:8.4f} | {stab:6.4f} | {rank}")

        lines.append("\n\n[Best Algorithm by Node Count]")
        lines.append("-" * 60)

        by_node = cross_analysis.get("by_node_count", {})
        for num_nodes in sorted(by_node.keys()):
            data = by_node[num_nodes]
            best = data.get("best_algorithm", "N/A")
            ranking = data.get("ranking", [])
            lines.append(f"\nNodes: {num_nodes}")
            lines.append(f"  Best Algorithm: {best}")
            if ranking:
                lines.append(f"  Ranking: {' > '.join(ranking)}")

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines))

        return str(filepath)

    def export_by_node_csv(self, node_results: Dict, filename: Optional[str] = None) -> str:
        """Export detailed results grouped by node count to CSV"""
        if filename is None:
            filename = f"{self._generate_report_id()}_by_node.csv"
        filepath = self.output_dir / filename

        with open(filepath, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                'Node Count', 'Algorithm', 'Avg Distance', 'Std Dev', 'Min Distance', 'Max Distance',
                'Avg Time (s)', 'Stability', 'Rank', 'Is Best'
            ])

            for num_nodes in sorted(node_results.keys()):
                result = node_results[num_nodes]
                comparison = result.get("comparison", {})
                comp_data = comparison.get("comparison", {})
                best_algo = comparison.get("best_algorithm", "")

                for algo, data in comp_data.items():
                    writer.writerow([
                        num_nodes,
                        data.get('algorithm', algo),
                        f"{data.get('mean_distance', 0):.2f}",
                        f"{data.get('std_distance', 0):.2f}",
                        f"{data.get('min_distance', 0):.2f}",
                        f"{data.get('max_distance', 0):.2f}",
                        f"{data.get('mean_time', 0):.4f}",
                        f"{data.get('stability_score', 0):.4f}",
                        data.get('rank', '?'),
                        'Yes' if algo == best_algo else 'No'
                    ])

        return str(filepath)

    def export_multi_node_report(self, multi_result: Dict, filename: Optional[str] = None) -> str:
        """Export complete text report for multi-node test"""
        if filename is None:
            filename = f"{self._generate_report_id()}_multi_node_report.txt"
        filepath = self.output_dir / filename

        lines = []
        lines.append("=" * 80)
        lines.append("TSP Multi-Node Benchmark Report".center(80))
        lines.append("=" * 80)

        test_config = multi_result.get("test_config", {})
        lines.append(f"\nTest Configuration:")
        lines.append(f"  Node Counts: {test_config.get('node_counts', [])}")
        lines.append(f"  Algorithms: {test_config.get('algorithms', [])}")
        lines.append(f"  Iterations per Group: {test_config.get('num_runs', 1)}")
        lines.append(f"  Test Time: {multi_result.get('timestamp', 'N/A')}")

        cross_analysis = multi_result.get("cross_analysis", {})
        recommendations = cross_analysis.get("recommendations", {})

        lines.append("\n" + "=" * 80)
        lines.append("Algorithm Recommendations (by node range)")
        lines.append("=" * 80)

        for size_name, rec in recommendations.items():
            range_str = rec.get("range", "N/A")
            recommended = rec.get("recommended", [])
            reason = rec.get("reason", "")
            lines.append(f"\n[{size_name.upper()}] Node Range: {range_str}")
            if recommended:
                lines.append(f"  ★ Recommended: {', '.join(recommended)}")
            if reason:
                lines.append(f"  Reason: {reason}")

        lines.append("\n" + "=" * 80)
        lines.append("Test Results by Node Count")
        lines.append("=" * 80)

        node_results = multi_result.get("node_results", {})
        for num_nodes in sorted(node_results.keys()):
            result = node_results[num_nodes]
            comparison = result.get("comparison", {})
            best_algo = comparison.get("best_algorithm", "N/A")
            ranked = comparison.get("ranked_algorithms", [])

            lines.append(f"\n--- {num_nodes} Nodes ---")
            lines.append(f"Best Algorithm: {best_algo}")
            lines.append(f"Ranking: {' > '.join(ranked) if ranked else 'N/A'}")

            comp_data = comparison.get("comparison", {})
            for algo, data in comp_data.items():
                is_best = "★ " if algo == best_algo.lower() else "  "
                lines.append(f"{is_best}{data.get('algorithm', algo)}:")
                lines.append(f"     Distance: {data.get('mean_distance', 0):.2f}m (±{data.get('std_distance', 0):.2f})")
                lines.append(f"     Time: {data.get('mean_time', 0)*1000:.2f}ms")
                lines.append(f"     Stability: {data.get('stability_score', 0):.2%}")

        lines.append("\n" + "=" * 80)

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines))

        return str(filepath)
