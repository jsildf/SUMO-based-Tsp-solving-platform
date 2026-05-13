"""
Benchmark Service API
"""

from flask import Flask, request, jsonify
import logging
from datetime import datetime
import sys
import os
import gc

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from src.core.benchmark import create_benchmark_service

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024
app.config['JSONIFY_PRETTYPRINT_REGULAR'] = False

benchmark_service = None


def get_benchmark_service():
    global benchmark_service
    if benchmark_service is None:
        benchmark_service = create_benchmark_service()
    return benchmark_service


@app.before_request
def log_request():
    logger.info(f"Request: {request.method} {request.path} - Content-Length: {request.content_length or 0}")


@app.after_request
def log_response(response):
    logger.info(f"Response: {response.status_code} - {request.path}")
    return response


@app.route('/api/benchmark/run', methods=['POST'])
def run_benchmark():
    """Run benchmark test"""
    try:
        data = request.json or {}

        num_nodes = data.get('num_nodes', 20)
        algorithms = data.get('algorithms', ['nn', 'ga', 'sa', 'aco'])
        num_runs = data.get('num_runs', 1)
        seed = data.get('seed')

        params = data.get('params', {})

        service = get_benchmark_service()
        test_case = service.generate_test_case(num_nodes, seed)

        result = service.run_benchmark(test_case, algorithms, num_runs, params)

        gc.collect()
        return jsonify(result)

    except Exception as e:
        logger.error(f"Benchmark test failed: {e}", exc_info=True)
        gc.collect()
        return jsonify({"success": False, "message": str(e)}), 500


@app.route('/api/benchmark/compare', methods=['POST'])
def compare_algorithms():
    """Compare specified algorithms"""
    try:
        data = request.json or {}

        num_nodes = data.get('num_nodes', 20)
        algorithms = data.get('algorithms', ['nn', 'ga', 'sa', 'aco'])
        num_runs = data.get('num_runs', 3)

        service = get_benchmark_service()
        test_case = service.generate_test_case(num_nodes)

        result = service.run_benchmark(test_case, algorithms, num_runs)

        summary = service.generate_summary(result)

        gc.collect()
        return jsonify({
            "success": True,
            "result": result,
            "summary": summary
        })

    except Exception as e:
        logger.error(f"Algorithm comparison failed: {e}", exc_info=True)
        gc.collect()
        return jsonify({"success": False, "message": str(e)}), 500


@app.route('/api/benchmark/export', methods=['POST'])
def export_results():
    """Export benchmark test results (unified export supporting both single and multi-node)"""
    try:
        data = request.json or {}

        benchmark_result = data.get('result', {})
        formats = data.get('formats', ['json', 'csv', 'text'])
        use_unified = data.get('use_unified', True)  # Export

        if not benchmark_result:
            return jsonify({"success": False, "message": "Missing benchmark result data"}), 400

        service = get_benchmark_service()
        
        # Export function
        if use_unified:
            export_paths = service.export_unified(benchmark_result, formats)
            # Analyze
            interval_analysis = service.get_interval_analysis(benchmark_result)
        else:
            # Export
            if 'node_results' in benchmark_result:
                export_paths = service.export_multi_node_results(benchmark_result, formats)
            else:
                export_paths = service.export_results(benchmark_result, formats)
            interval_analysis = None

        gc.collect()
        
        response = {
            "success": True,
            "exported_files": export_paths,
            "use_unified": use_unified
        }
        
        if interval_analysis:
            response['interval_analysis'] = interval_analysis
        
        return jsonify(response)

    except Exception as e:
        logger.error(f"Export failed: {e}", exc_info=True)
        gc.collect()
        return jsonify({"success": False, "message": str(e)}), 500


@app.route('/api/benchmark/multi_node', methods=['POST'])
def run_multi_node_benchmark():
    """Run multi-node count benchmark test"""
    try:
        data = request.json or {}

        node_counts = data.get('node_counts', [10, 20, 30, 40, 50])
        algorithms = data.get('algorithms', ['nn', 'ga', 'sa', 'aco'])
        num_runs = data.get('num_runs', 5)

        logger.info(f"Starting multi-node benchmark: nodes={node_counts}, algorithms={algorithms}, iterations={num_runs}")

        service = get_benchmark_service()
        result = service.run_multi_node_benchmark(node_counts, algorithms, num_runs)

        gc.collect()
        return jsonify(result)

    except Exception as e:
        logger.error(f"Multi-node benchmark failed: {e}", exc_info=True)
        gc.collect()
        return jsonify({"success": False, "message": str(e)}), 500


@app.route('/api/benchmark/multi_node/export', methods=['POST'])
def export_multi_node_results():
    """Export multi-node benchmark test results"""
    try:
        data = request.json or {}

        multi_result = data.get('result', {})
        formats = data.get('formats', ['json', 'csv', 'text'])

        if not multi_result:
            return jsonify({"success": False, "message": "Missing multi-node test result data"}), 400

        service = get_benchmark_service()
        export_paths = service.export_multi_node_results(multi_result, formats)

        gc.collect()
        return jsonify({
            "success": True,
            "exported_files": export_paths
        })

    except Exception as e:
        logger.error(f"Export multi-node results failed: {e}", exc_info=True)
        gc.collect()
        return jsonify({"success": False, "message": str(e)}), 500


@app.route('/api/benchmark/summary', methods=['GET'])
def get_summary():
    """Get benchmark test summary format"""
    return """
    # Benchmark API Usage

    ## Endpoints

    ### 1. Run Benchmark
    POST /api/benchmark/run
    {
        "num_nodes": 20,
        "algorithms": ["nn", "ga", "sa", "aco"],
        "num_runs": 1,
        "seed": 42,
        "params": {
            "ga": {"population_size": 100},
            "sa": {"initial_temp": 10000}
        }
    }

    ### 2. Compare Algorithms
    POST /api/benchmark/compare
    {
        "num_nodes": 20,
        "algorithms": ["nn", "ga", "sa", "aco"],
        "num_runs": 3
    }

    ### 3. Export Results
    POST /api/benchmark/export
    {
        "result": {...},
        "formats": ["json", "csv", "text"]
    }

    ## Algorithms
    - nn / nearest_neighbor: Nearest Neighbor + 2-opt
    - ga / genetic: Genetic Algorithm + 2-opt
    - sa / simulated_annealing: Simulated Annealing + 2-opt
    - aco / ant_colony: Ant Colony Optimization + 2-opt
    """


@app.route('/api/benchmark/test_case', methods=['POST'])
def generate_test_case():
    """Generate test case"""
    try:
        data = request.json or {}

        num_nodes = data.get('num_nodes', 20)
        seed = data.get('seed')

        service = get_benchmark_service()
        test_case = service.generate_test_case(num_nodes, seed)

        return jsonify({
            "success": True,
            "test_case": {
                "node_ids": test_case["node_ids"],
                "num_nodes": test_case["num_nodes"],
                "seed": test_case["seed"]
            }
        })

    except Exception as e:
        logger.error(f"Test case generation failed: {e}", exc_info=True)
        gc.collect()
        return jsonify({"success": False, "message": str(e)}), 500


@app.route('/api/benchmark/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "service": "Benchmark Service",
        "timestamp": datetime.now().isoformat()
    })


@app.route('/api/benchmark/ping', methods=['GET'])
def ping():
    """Lightweight ping endpoint - always responds quickly"""
    return jsonify({
        "status": "pong",
        "service": "Benchmark Service",
        "timestamp": datetime.now().isoformat()
    })


@app.route('/api/benchmark/gc', methods=['POST'])
def force_gc():
    """Force garbage collection"""
    try:
        collected = gc.collect()
        logger.info(f"Garbage collection completed, collected {collected} objects")
        return jsonify({
            "success": True,
            "message": f"Garbage collection completed, collected {collected} objects"
        })
    except Exception as e:
        logger.error(f"GC failed: {e}")
        return jsonify({"success": False, "message": str(e)}), 500


@app.route('/api/benchmark/analyze_history', methods=['POST'])
def analyze_history():
    """Analyze historical benchmark data by node intervals"""
    try:
        data = request.json or {}
        
        service = get_benchmark_service()
        
        # Analyze
        analysis = service.analyze_history_by_interval()
        
        # Generate report
        report = service.generate_history_report(analysis)
        
        # Save report to file
        save_report = data.get('save_report', False)
        report_path = None
        if save_report:
            import os
            from datetime import datetime
            report_dir = "benchmark_results"
            if not os.path.exists(report_dir):
                os.makedirs(report_dir)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            report_path = os.path.join(report_dir, f"history_analysis_report_{timestamp}.txt")
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(report)
        
        gc.collect()
        
        response = {
            "success": True,
            "analysis": analysis,
            "report": report
        }
        
        if report_path:
            response['report_path'] = report_path
        
        return jsonify(response)

    except Exception as e:
        logger.error(f"History analysis failed: {e}", exc_info=True)
        gc.collect()
        return jsonify({"success": False, "message": str(e)}), 500


@app.route('/api/benchmark/interval_analysis', methods=['POST'])
def get_interval_analysis():
    """Get interval analysis for a benchmark result"""
    try:
        data = request.json or {}
        
        result = data.get('result', {})
        if not result:
            return jsonify({"success": False, "message": "Missing benchmark result data"}), 400
        
        service = get_benchmark_service()
        interval_analysis = service.get_interval_analysis(result)
        
        gc.collect()
        
        return jsonify({
            "success": True,
            "interval_analysis": interval_analysis
        })

    except Exception as e:
        logger.error(f"Interval analysis failed: {e}", exc_info=True)
        gc.collect()
        return jsonify({"success": False, "message": str(e)}), 500


if __name__ == '__main__':
    logger.info("=" * 60)
    logger.info("Benchmark Service Starting")
    logger.info("Endpoints: /api/benchmark/run, /api/benchmark/compare")
    logger.info("=" * 60)
    app.run(host="0.0.0.0", port=5002, debug=False, threaded=True, use_reloader=False)