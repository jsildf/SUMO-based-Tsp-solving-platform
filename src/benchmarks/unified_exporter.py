"""
统一导出模块 - 支持单节点和多节点基准测试结果的统一导出
"""

import json
import csv
import os
from datetime import datetime
from typing import Dict, List, Optional, Any
import logging

logger = logging.getLogger(__name__)


class NodeIntervalAnalyzer:
    """节点区间分析器 - 按节点数区间分组分析"""
    
    def __init__(self, interval_size: int = 10):
        self.interval_size = interval_size
    
    def get_interval_key(self, node_count: int) -> str:
        """获取节点数对应的区间键"""
        start = (node_count // self.interval_size) * self.interval_size
        end = start + self.interval_size - 1
        return f"{start}-{end}"
    
    def get_interval_range(self, node_count: int) -> tuple:
        """获取节点数对应的区间范围"""
        start = (node_count // self.interval_size) * self.interval_size
        end = start + self.interval_size - 1
        return (start, end)
    
    def group_by_interval(self, results: Dict) -> Dict[str, List[Dict]]:
        """按节点区间分组结果"""
        grouped = {}
        
        # Handle multi-node results
        if 'node_results' in results:
            for node_count, result in results['node_results'].items():
                interval_key = self.get_interval_key(int(node_count))
                if interval_key not in grouped:
                    grouped[interval_key] = []
                grouped[interval_key].append({
                    'node_count': int(node_count),
                    'result': result
                })
        # Handle single-node results
        elif 'test_case' in results and 'comparison' in results:
            node_count = results['test_case'].get('num_nodes', 0)
            interval_key = self.get_interval_key(node_count)
            if interval_key not in grouped:
                grouped[interval_key] = []
            grouped[interval_key].append({
                'node_count': node_count,
                'result': results
            })
        
        return grouped
    
    def calculate_interval_statistics(self, interval_data: List[Dict]) -> Dict:
        """Calculate interval statistics"""
        if not interval_data:
            return {}
        
        all_algorithms = set()
        algo_stats = {}
        
        for item in interval_data:
            result = item['result']
            comparison = result.get('comparison', {})
            comp_data = comparison.get('comparison', {})
            
            for algo, data in comp_data.items():
                all_algorithms.add(algo)
                if algo not in algo_stats:
                    algo_stats[algo] = {
                        'distances': [],
                        'times': [],
                        'stability_scores': []
                    }
                algo_stats[algo]['distances'].append(data.get('mean_distance', 0))
                algo_stats[algo]['times'].append(data.get('mean_time', 0))
                algo_stats[algo]['stability_scores'].append(data.get('stability_score', 0))
        
        # Calculate average values
        statistics = {}
        for algo in all_algorithms:
            stats = algo_stats[algo]
            distances = stats['distances']
            times = stats['times']
            stabilities = stats['stability_scores']
            
            statistics[algo] = {
                'avg_distance': sum(distances) / len(distances) if distances else 0,
                'avg_time': sum(times) / len(times) if times else 0,
                'avg_stability': sum(stabilities) / len(stabilities) if stabilities else 0,
                'test_count': len(distances)
            }
        
        # Find best algorithm
        if statistics:
            best_algo = min(statistics.keys(), 
                          key=lambda k: statistics[k]['avg_distance'])
            statistics['best_algorithm'] = best_algo
        
        return statistics


class UnifiedExporter:
    """统一导出器 - 支持单节点和多节点结果的统一导出"""
    
    def __init__(self, output_dir: str = "benchmark_results"):
        self.output_dir = output_dir
        self.interval_analyzer = NodeIntervalAnalyzer(interval_size=10)
        
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
    
    def export_unified(self, result: Dict, formats: List[str] = None) -> Dict[str, str]:
        """
        Unified export method - handles any type of benchmark test results
        
        Args:
            result: Benchmark test results (single-node or multi-node)
            formats: Export format list ['json', 'csv', 'text']
        
        Returns:
            Dictionary of export file paths
        """
        formats = formats or ['json', 'csv', 'text']
        exported_files = {}
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Group
        interval_grouped = self.interval_analyzer.group_by_interval(result)
        
        # Calculate interval statistics
        interval_stats = {}
        for interval_key, data in interval_grouped.items():
            interval_stats[interval_key] = self.interval_analyzer.calculate_interval_statistics(data)
        
        # Build unified data structure
        unified_data = {
            'export_info': {
                'timestamp': datetime.now().isoformat(),
                'export_type': 'unified',
                'interval_size': self.interval_analyzer.interval_size
            },
            'interval_analysis': interval_stats,
            'interval_grouped': interval_grouped,
            'raw_result': result
        }
        
        if 'json' in formats:
            exported_files['json'] = self._export_json_unified(unified_data, timestamp)
        
        if 'csv' in formats:
            csv_files = self._export_csv_unified(unified_data, timestamp)
            exported_files.update(csv_files)
        
        if 'text' in formats:
            exported_files['text'] = self._export_text_unified(unified_data, timestamp)
        
        return exported_files
    
    def _export_json_unified(self, unified_data: Dict, timestamp: str) -> str:
        """导出统一JSON格式"""
        filename = f"unified_benchmark_{timestamp}.json"
        filepath = os.path.join(self.output_dir, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(unified_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Unified JSON export complete: {filepath}")
        return filepath
    
    def _export_csv_unified(self, unified_data: Dict, timestamp: str) -> Dict[str, str]:
        """Export unified CSV format"""
        files = {}
        
        # 1. Interval statistics CSV
        interval_stats = unified_data.get('interval_analysis', {})
        if interval_stats:
            filename = f"unified_interval_stats_{timestamp}.csv"
            filepath = os.path.join(self.output_dir, filename)
            
            with open(filepath, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['Interval', 'Algorithm', 'Avg Distance', 'Avg Time', 
                               'Avg Stability', 'Test Count', 'Is Best'])
                
                for interval, stats in interval_stats.items():
                    best_algo = stats.get('best_algorithm', '')
                    for algo, data in stats.items():
                        if algo == 'best_algorithm':
                            continue
                        is_best = 'Yes' if algo == best_algo else 'No'
                        writer.writerow([
                            interval,
                            algo,
                            f"{data['avg_distance']:.2f}",
                            f"{data['avg_time']:.4f}",
                            f"{data['avg_stability']:.4f}",
                            data['test_count'],
                            is_best
                        ])
            
            files['csv_interval_stats'] = filepath
            logger.info(f"Interval statistics CSV export complete: {filepath}")
        
        # 2. Detailed results CSV
        interval_grouped = unified_data.get('interval_grouped', {})
        if interval_grouped:
            filename = f"unified_detailed_results_{timestamp}.csv"
            filepath = os.path.join(self.output_dir, filename)
            
            with open(filepath, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(['Interval', 'Node Count', 'Algorithm', 'Distance', 
                               'Time', 'Rank', 'Stability'])
                
                for interval, items in interval_grouped.items():
                    for item in items:
                        node_count = item['node_count']
                        result = item['result']
                        comparison = result.get('comparison', {})
                        comp_data = comparison.get('comparison', {})
                        
                        for algo, data in comp_data.items():
                            writer.writerow([
                                interval,
                                node_count,
                                algo,
                                f"{data.get('mean_distance', 0):.2f}",
                                f"{data.get('mean_time', 0):.4f}",
                                data.get('rank', 0),
                                f"{data.get('stability_score', 0):.4f}"
                            ])
            
            files['csv_detailed'] = filepath
            logger.info(f"Detailed results CSV export complete: {filepath}")
        
        return files
    
    def _export_text_unified(self, unified_data: Dict, timestamp: str) -> str:
        """Export unified text report"""
        filename = f"unified_benchmark_report_{timestamp}.txt"
        filepath = os.path.join(self.output_dir, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("Unified Benchmark Report\n")
            f.write("=" * 80 + "\n")
            f.write(f"Export time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Interval size: {unified_data['export_info']['interval_size']} nodes\n")
            f.write("=" * 80 + "\n\n")
            
            # Analyze
            interval_stats = unified_data.get('interval_analysis', {})
            if interval_stats:
                f.write("[Node Interval Analysis]\n")
                f.write("-" * 80 + "\n")
                
                for interval in sorted(interval_stats.keys()):
                    stats = interval_stats[interval]
                    f.write(f"\n区间 {interval}:\n")
                    
                    best_algo = stats.get('best_algorithm', 'N/A')
                    f.write(f"  最优算法: {best_algo}\n")
                    
                    for algo, data in stats.items():
                        if algo == 'best_algorithm':
                            continue
                        marker = " ★" if algo == best_algo else ""
                        f.write(f"  - {algo}{marker}\n")
                        f.write(f"      Average distance: {data['avg_distance']:.2f}\n")
                        f.write(f"      Average time: {data['avg_time']:.4f}s\n")
                        f.write(f"      Average stability: {data['avg_stability']:.4f}\n")
                        f.write(f"      Test count: {data['test_count']}\n")
            
            # Detailed results
            interval_grouped = unified_data.get('interval_grouped', {})
            if interval_grouped:
                f.write("\n\n[Detailed Test Results]\n")
                f.write("-" * 80 + "\n")
                
                for interval in sorted(interval_grouped.keys()):
                    items = interval_grouped[interval]
                    f.write(f"\nInterval {interval}:\n")
                    
                    for item in items:
                        node_count = item['node_count']
                        result = item['result']
                        comparison = result.get('comparison', {})
                        best_algo = comparison.get('best_algorithm', 'N/A')
                        
                        f.write(f"  {node_count} nodes - Best: {best_algo}\n")
                        
                        comp_data = comparison.get('comparison', {})
                        for algo, data in sorted(comp_data.items(), 
                                                key=lambda x: x[1].get('rank', 99)):
                            f.write(f"    {data.get('rank', 0)}. {algo}: "
                                   f"Distance={data.get('mean_distance', 0):.2f}, "
                                   f"Time={data.get('mean_time', 0):.4f}s\n")
            
            f.write("\n" + "=" * 80 + "\n")
            f.write("End of Report\n")
            f.write("=" * 80 + "\n")
        
        logger.info(f"Unified text report export complete: {filepath}")
        return filepath


class HistoryAnalyzer:
    """History data analyzer - supports node interval dimension historical data analysis"""
    
    def __init__(self, history_dir: str = "benchmark_results"):
        self.history_dir = history_dir
        self.interval_analyzer = NodeIntervalAnalyzer(interval_size=10)
    
    def load_history(self) -> List[Dict]:
        """Load historical benchmark test results"""
        history = []
        
        if not os.path.exists(self.history_dir):
            return history
        
        for filename in os.listdir(self.history_dir):
            if filename.endswith('.json'):
                filepath = os.path.join(self.history_dir, filename)
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        # Load unified format results
                        if data.get('export_info', {}).get('export_type') == 'unified':
                            history.append(data)
                except Exception as e:
                    logger.warning(f"加载历史文件失败 {filename}: {e}")
        
        return history
    
    def analyze_by_interval(self, history: List[Dict] = None) -> Dict:
        """按节点区间分析历史数据"""
        if history is None:
            history = self.load_history()
        
        interval_data = {}
        
        for record in history:
            interval_analysis = record.get('interval_analysis', {})
            
            for interval, stats in interval_analysis.items():
                if interval not in interval_data:
                    interval_data[interval] = []
                interval_data[interval].append(stats)
        
        # Calculate cross-time interval statistics
        cross_time_stats = {}
        for interval, stats_list in interval_data.items():
            cross_time_stats[interval] = self._aggregate_interval_stats(stats_list)
        
        return {
            'interval_analysis': cross_time_stats,
            'record_count': len(history),
            'analysis_time': datetime.now().isoformat()
        }
    
    def _aggregate_interval_stats(self, stats_list: List[Dict]) -> Dict:
        """Aggregate interval statistics from multiple time points"""
        if not stats_list:
            return {}
        
        # Collect all algorithms
        all_algos = set()
        for stats in stats_list:
            all_algos.update([k for k in stats.keys() if k != 'best_algorithm'])
        
        aggregated = {}
        for algo in all_algos:
            distances = []
            times = []
            stabilities = []
            
            for stats in stats_list:
                if algo in stats and algo != 'best_algorithm':
                    data = stats[algo]
                    distances.append(data.get('avg_distance', 0))
                    times.append(data.get('avg_time', 0))
                    stabilities.append(data.get('avg_stability', 0))
            
            if distances:
                aggregated[algo] = {
                    'avg_distance': sum(distances) / len(distances),
                    'min_distance': min(distances),
                    'max_distance': max(distances),
                    'avg_time': sum(times) / len(times),
                    'avg_stability': sum(stabilities) / len(stabilities),
                    'record_count': len(distances)
                }
        
        # Find best algorithm
        if aggregated:
            best = min(aggregated.keys(), 
                      key=lambda k: aggregated[k]['avg_distance'])
            aggregated['best_algorithm'] = best
        
        return aggregated
    
    def generate_history_report(self, analysis: Dict) -> str:
        """生成历史分析报告"""
        lines = []
        lines.append("=" * 80)
        lines.append("历史数据分析报告（按节点区间）")
        lines.append("=" * 80)
        lines.append(f"分析时间: {analysis.get('analysis_time', 'N/A')}")
        lines.append(f"历史记录数: {analysis.get('record_count', 0)}")
        lines.append("=" * 80)
        
        interval_analysis = analysis.get('interval_analysis', {})
        
        for interval in sorted(interval_analysis.keys()):
            stats = interval_analysis[interval]
            lines.append(f"\n【区间 {interval}】")
            lines.append("-" * 80)
            
            best_algo = stats.get('best_algorithm', 'N/A')
            lines.append(f"综合最优算法: {best_algo}")
            lines.append("")
            
            # Sort
            algo_list = [(k, v) for k, v in stats.items() if k != 'best_algorithm']
            algo_list.sort(key=lambda x: x[1].get('avg_distance', float('inf')))
            
            for rank, (algo, data) in enumerate(algo_list, 1):
                marker = " ★" if algo == best_algo else ""
                lines.append(f"{rank}. {algo}{marker}")
                lines.append(f"   平均距离: {data.get('avg_distance', 0):.2f} "
                           f"(范围: {data.get('min_distance', 0):.2f} - {data.get('max_distance', 0):.2f})")
                lines.append(f"   平均时间: {data.get('avg_time', 0):.4f}s")
                lines.append(f"   平均稳定性: {data.get('avg_stability', 0):.4f}")
                lines.append(f"   记录数: {data.get('record_count', 0)}")
                lines.append("")
        
        lines.append("=" * 80)
        lines.append("报告结束")
        lines.append("=" * 80)
        
        return "\n".join(lines)
