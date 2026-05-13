from flask import Flask, request, jsonify
import json
import os
import sys
import numpy as np
import pandas as pd
import logging
import random
import time
import gc
from datetime import datetime
from typing import Dict, List, Optional

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.core.tsp_solver import create_solver, TSPSolver, AlgorithmRegistry

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024
app.config['JSONIFY_PRETTYPRINT_REGULAR'] = False

CONFIG = {
    "matrix_file": os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "matrices", "distance_matrix.csv"),
    "depot_id": "candidate_357",
    "max_tasks": 100,
    "min_tasks": 1,
    "default_tasks": 20
}

GA_PARAMS = {
    "population_size": 50,
    "max_generations": 100,
    "crossover_rate": 0.85,
    "mutation_rate": 0.15,
    "elite_size": 3,
    "tournament_size": 5
}

SA_PARAMS = {
    "initial_temp": 10000.0,
    "final_temp": 1.0,
    "cooling_rate": 0.9995,
    "iterations_per_temp": 100,
    "max_no_improve": 500
}

ACO_PARAMS = {
    "n_ants": 10,
    "n_iterations": 50,
    "alpha": 1.0,
    "beta": 2.0,
    "rho": 0.5,
    "q0": 0.5,
    "pheromone_deposit": 100.0
}

ALGORITHM_COLORS = {
    "nearest_neighbor": [255, 255, 0, 255],
    "genetic": [0, 255, 0, 255],
    "simulated_annealing": [255, 0, 255, 255],
    "ant_colony": [0, 255, 255, 255]
}


@app.before_request
def log_request():
    logger.info(f"Request: {request.method} {request.path} - Content-Length: {request.content_length or 0}")


@app.after_request
def log_response(response):
    logger.info(f"Response: {response.status_code} - {request.path}")
    gc.collect()
    return response


class TSPService:
    def __init__(self, matrix_file: str):
        logger.info(f"Loading distance matrix: {matrix_file}")
        self.df = pd.read_csv(matrix_file, index_col=0)
        self.node_ids = self.df.index.tolist()
        self.n = len(self.node_ids)
        self.distance_matrix = self.df.values
        logger.info(f"Matrix loading completed: {self.n}x{self.n}")

    def get_depot(self) -> str:
        return CONFIG["depot_id"]

    def node_id_to_index(self, node_id: str) -> int:
        return self.node_ids.index(node_id)

    def index_to_node_id(self, idx: int) -> str:
        return self.node_ids[idx]

    def solve_tsp(self, selected_node_ids: List[str],
                  algorithm: str = "compare",
                  ga_config: Optional[dict] = None,
                  sa_config: Optional[dict] = None,
                  aco_config: Optional[dict] = None) -> Dict:
        start_time = time.time()

        if CONFIG["depot_id"] not in selected_node_ids:
            selected_node_ids = [CONFIG["depot_id"]] + selected_node_ids

        indices = [self.node_id_to_index(nid) for nid in selected_node_ids]
        sub_matrix = self.distance_matrix[np.ix_(indices, indices)]

        solver = create_solver(sub_matrix, 0)

        algorithm = algorithm.lower()

        try:
            if algorithm == "all":
                result = solver.solve_and_compare_all(ga_config or GA_PARAMS, sa_config or SA_PARAMS, aco_config or ACO_PARAMS)
                return self._format_all_algorithms_result(result, selected_node_ids, start_time)

            elif algorithm == "compare":
                result = solver.solve_and_compare(ga_config or GA_PARAMS)
                return self._format_comparison_result(result, selected_node_ids, start_time)

            elif algorithm in ["nearest_neighbor", "nn"]:
                solution = solver.solve_nn()
                return self._format_single_result(solution, selected_node_ids, start_time)

            elif algorithm in ["genetic", "ga"]:
                solution = solver.solve_ga(**(ga_config or GA_PARAMS))
                return self._format_single_result(solution, selected_node_ids, start_time)

            elif algorithm in ["simulated_annealing", "sa"]:
                solution = solver.solve_sa(**(sa_config or SA_PARAMS))
                return self._format_single_result(solution, selected_node_ids, start_time)

            elif algorithm in ["ant_colony", "aco"]:
                solution = solver.solve_aco(**(aco_config or ACO_PARAMS))
                return self._format_single_result(solution, selected_node_ids, start_time)

            else:
                result = solver.solve_and_compare_all(sa_config or SA_PARAMS, aco_config or ACO_PARAMS)
                return self._format_all_algorithms_result(result, selected_node_ids, start_time)
        finally:
            del solver
            gc.collect()

    def _format_single_result(self, solution, selected_node_ids: List[str], start_time: float) -> Dict:
        original_order = [selected_node_ids[i] for i in solution.path]
        if original_order[0] == CONFIG["depot_id"] and original_order[-1] != CONFIG["depot_id"]:
            original_order.append(CONFIG["depot_id"])
        return {
            "success": True,
            "algorithm": solution.algorithm,
            "order": original_order,
            "total_distance": round(solution.total_distance, 2),
            "node_ids": original_order,
            "compute_time": round(solution.compute_time + (time.time() - start_time), 4),
            "iterations": solution.iterations,
            "metrics": solution.metrics,
            "timestamp": datetime.now().isoformat()
        }

    def _format_comparison_result(self, result, selected_node_ids: List[str], start_time: float) -> Dict:
        nn_sol = result["nn_solution"]
        ga_sol = result["ga_solution"]
        winner = result["winner"]
        improvement = result["improvement_percentage"]

        nn_order = [selected_node_ids[i] for i in nn_sol.path]
        ga_order = [selected_node_ids[i] for i in ga_sol.path]

        if nn_order[0] == CONFIG["depot_id"] and nn_order[-1] != CONFIG["depot_id"]:
            nn_order.append(CONFIG["depot_id"])
        if ga_order[0] == CONFIG["depot_id"] and ga_order[-1] != CONFIG["depot_id"]:
            ga_order.append(CONFIG["depot_id"])

        best = ga_sol if "Genetic" in winner else nn_sol
        best_order = [selected_node_ids[i] for i in best.path]
        if best_order[0] == CONFIG["depot_id"] and best_order[-1] != CONFIG["depot_id"]:
            best_order.append(CONFIG["depot_id"])

        return {
            "success": True,
            "winner": winner,
            "improvement_percentage": improvement,
            "compute_time": round(time.time() - start_time, 4),
            "timestamp": datetime.now().isoformat(),
            "routes": [
                {
                    "algorithm": nn_sol.algorithm,
                    "order": nn_order,
                    "total_distance": round(nn_sol.total_distance, 2),
                    "compute_time": round(nn_sol.compute_time, 4),
                    "metrics": nn_sol.metrics,
                    "color": ALGORITHM_COLORS["nearest_neighbor"]
                },
                {
                    "algorithm": ga_sol.algorithm,
                    "order": ga_order,
                    "total_distance": round(ga_sol.total_distance, 2),
                    "compute_time": round(ga_sol.compute_time, 4),
                    "iterations": ga_sol.iterations,
                    "metrics": ga_sol.metrics,
                    "color": ALGORITHM_COLORS["genetic"]
                }
            ],
            "best": {
                "algorithm": winner,
                "order": best_order,
                "total_distance": round(best.total_distance, 2),
                "compute_time": round(best.compute_time, 4)
            }
        }

    def _format_all_algorithms_result(self, result, selected_node_ids: List[str], start_time: float) -> Dict:
        winner = result["winner"]
        winner_algo = result["winner_algo"]
        algorithms_data = result["algorithms"]

        routes = []
        for algo_name, algo_data in algorithms_data.items():
            path_key = algo_name.replace(" ", "_").lower()
            if algo_name == "nearest_neighbor":
                path_key = "nn"
            sol = result["solutions"].get(algo_name.replace(" ", "_").lower())
            if sol is None:
                continue

            order = [selected_node_ids[i] for i in sol.path]
            if order[0] == CONFIG["depot_id"] and order[-1] != CONFIG["depot_id"]:
                order.append(CONFIG["depot_id"])
            color = ALGORITHM_COLORS.get(algo_name, [255, 255, 255, 255])

            routes.append({
                "algorithm": algo_data["algorithm"],
                "order": order,
                "total_distance": algo_data["total_distance"],
                "compute_time": algo_data["compute_time"],
                "iterations": algo_data["iterations"],
                "metrics": algo_data["metrics"],
                "color": color
            })

        best_order = [selected_node_ids[i] for i in result["solutions"][winner_algo].path]
        if best_order[0] == CONFIG["depot_id"] and best_order[-1] != CONFIG["depot_id"]:
            best_order.append(CONFIG["depot_id"])

        return {
            "success": True,
            "winner": winner,
            "winner_algo": winner_algo,
            "improvement_percentage": result["improvement_percentage"],
            "compute_time": round(time.time() - start_time, 4),
            "timestamp": datetime.now().isoformat(),
            "routes": routes,
            "best": {
                "algorithm": winner,
                "order": best_order,
                "total_distance": result["best"]["total_distance"],
                "compute_time": result["best"]["compute_time"],
                "iterations": result["best"]["iterations"]
            },
            "algorithms": algorithms_data
        }


od_service = TSPService(CONFIG["matrix_file"])


@app.route('/api/tsp/solve', methods=['POST'])
def solve_tsp():
    try:
        data = request.json or {}

        if "task_node_ids" in data:
            selected_node_ids = data["task_node_ids"]
        elif "task_indices" in data:
            selected_node_ids = [od_service.index_to_node_id(i) for i in data["task_indices"]]
        else:
            num_tasks = data.get("num_tasks", CONFIG["default_tasks"])
            num_tasks = max(CONFIG["min_tasks"], min(num_tasks, CONFIG["max_tasks"]))
            available = [nid for nid in od_service.node_ids if nid != CONFIG["depot_id"]]
            selected_node_ids = random.sample(available, min(num_tasks, len(available)))

        algorithm = data.get("algorithm", "compare")
        ga_config = data.get("ga_params")
        sa_config = data.get("sa_params")
        aco_config = data.get("aco_params")

        result = od_service.solve_tsp(selected_node_ids, algorithm, ga_config, sa_config, aco_config)
        return jsonify(result)

    except Exception as e:
        logger.error(f"TSP solving failed: {e}", exc_info=True)
        gc.collect()
        return jsonify({"success": False, "message": str(e)}), 500


@app.route('/api/tsp/compare', methods=['POST'])
def compare_algorithms():
    try:
        data = request.json or {}
        selected_node_ids = data.get("task_node_ids", [])

        if not selected_node_ids:
            num_tasks = data.get("num_tasks", CONFIG["default_tasks"])
            available = [nid for nid in od_service.node_ids if nid != CONFIG["depot_id"]]
            selected_node_ids = random.sample(available, min(num_tasks, len(available)))

        algorithm = data.get("algorithm", "compare")
        ga_config = data.get("ga_params")
        sa_config = data.get("sa_params")
        aco_config = data.get("aco_params")

        result = od_service.solve_tsp(selected_node_ids, algorithm, ga_config, sa_config, aco_config)
        return jsonify(result)

    except Exception as e:
        logger.error(f"Algorithm comparison failed: {e}", exc_info=True)
        gc.collect()
        return jsonify({"success": False, "message": str(e)}), 500


@app.route('/api/tsp/compare/all', methods=['POST'])
def compare_all_algorithms():
    try:
        data = request.json or {}
        selected_node_ids = data.get("task_node_ids", [])

        if not selected_node_ids:
            num_tasks = data.get("num_tasks", CONFIG["default_tasks"])
            available = [nid for nid in od_service.node_ids if nid != CONFIG["depot_id"]]
            selected_node_ids = random.sample(available, min(num_tasks, len(available)))

        result = od_service.solve_tsp(selected_node_ids, "all", GA_PARAMS, SA_PARAMS, ACO_PARAMS)
        return jsonify(result)

    except Exception as e:
        logger.error(f"All algorithms comparison failed: {e}", exc_info=True)
        gc.collect()
        return jsonify({"success": False, "message": str(e)}), 500


@app.route('/api/tsp/generate_tasks', methods=['POST'])
def generate_tasks():
    try:
        data = request.json or {}
        num_tasks = data.get("num_tasks", CONFIG["default_tasks"])
        num_tasks = max(CONFIG["min_tasks"], min(num_tasks, CONFIG["max_tasks"]))

        available = [nid for nid in od_service.node_ids if nid != CONFIG["depot_id"]]
        selected = random.sample(available, min(num_tasks, len(available)))

        return jsonify({
            "success": True,
            "task_node_ids": selected,
            "depot_id": CONFIG["depot_id"]
        })
    except Exception as e:
        logger.error(f"Task generation failed: {e}")
        gc.collect()
        return jsonify({"success": False, "message": str(e)}), 500


@app.route('/api/tsp/algorithms', methods=['GET'])
def list_algorithms():
    return jsonify({
        "success": True,
        "algorithms": {
            "nearest_neighbor": {
                "name": "Nearest Neighbor + 2-opt",
                "description": "Greedy algorithm, fast but may get stuck in local optimum",
                "time_complexity": "O(n^2)",
                "params": {}
            },
            "genetic": {
                "name": "Genetic Algorithm + 2-opt",
                "description": "Genetic algorithm, strong global search capability",
                "time_complexity": "O(g * p * n^2)",
                "params": GA_PARAMS
            },
            "simulated_annealing": {
                "name": "Simulated Annealing + 2-opt",
                "description": "Simulated annealing algorithm, suitable for large-scale problems",
                "time_complexity": "O(iterations * n^2)",
                "params": SA_PARAMS
            },
            "ant_colony": {
                "name": "Ant Colony Optimization + 2-opt",
                "description": "Ant colony algorithm, heuristic search",
                "time_complexity": "O(n_iterations * n_ants * n^2)",
                "params": ACO_PARAMS
            }
        }
    })


@app.route('/api/tsp/config', methods=['GET'])
def get_config():
    return jsonify({
        "success": True,
        "config": CONFIG,
        "ga_params": GA_PARAMS,
        "sa_params": SA_PARAMS,
        "aco_params": ACO_PARAMS,
        "algorithms": ["nearest_neighbor", "genetic", "simulated_annealing", "ant_colony", "all", "compare"]
    })


@app.route('/api/tsp/config', methods=['POST'])
def update_config():
    try:
        data = request.json or {}

        if "ga_params" in data:
            GA_PARAMS.update(data["ga_params"])

        if "sa_params" in data:
            SA_PARAMS.update(data["sa_params"])

        if "aco_params" in data:
            ACO_PARAMS.update(data["aco_params"])

        if "depot_id" in data:
            CONFIG["depot_id"] = data["depot_id"]

        return jsonify({
            "success": True,
            "config": CONFIG,
            "ga_params": GA_PARAMS,
            "sa_params": SA_PARAMS,
            "aco_params": ACO_PARAMS
        })
    except Exception as e:
        gc.collect()
        return jsonify({"success": False, "message": str(e)}), 500


@app.route('/api/tsp/health', methods=['GET'])
def health():
    return jsonify({
        "status": "healthy",
        "service": "TSP Solver (Multi-Algorithm)",
        "algorithms": list(AlgorithmRegistry.list_algorithms()),
        "timestamp": datetime.now().isoformat()
    })


@app.route('/api/tsp/ping', methods=['GET'])
def ping():
    """Lightweight ping endpoint - always responds quickly"""
    return jsonify({
        "status": "pong",
        "service": "TSP Solver",
        "timestamp": datetime.now().isoformat()
    })


@app.route('/api/tsp/gc', methods=['POST'])
def force_gc():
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


if __name__ == '__main__':
    logger.info("=" * 60)
    logger.info("TSP Service Starting (4-Algorithm Version)")
    logger.info(f"Matrix: {CONFIG['matrix_file']}, Depot: {CONFIG['depot_id']}")
    logger.info(f"Available algorithms: {AlgorithmRegistry.list_algorithms()}")
    logger.info("=" * 60)
    app.run(host="0.0.0.0", port=5001, debug=False, threaded=True, use_reloader=False)