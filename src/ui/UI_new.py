import customtkinter as ctk
from tkinter import scrolledtext
from collections import deque
import requests
import threading
import re
from datetime import datetime


AGENT_URL = "http://localhost:5000/api/agent/message"
TSP_URL = "http://localhost:5001/api/tsp/health"
TSP_PING_URL = "http://localhost:5001/api/tsp/ping"
BENCHMARK_URL = "http://localhost:5002/api/benchmark/run"
BENCHMARK_PING_URL = "http://localhost:5002/api/benchmark/ping"
BENCHMARK_ANALYZE_URL = "http://localhost:5002/api/benchmark/analyze_history"


class UserContext:
    """User Context Manager - Stores planning history and analysis results"""

    def __init__(self, max_size: int = 10):
        self.planning_history = deque(maxlen=max_size)
        self.benchmark_history = deque(maxlen=max_size)
        self.multi_node_history = deque(maxlen=max_size)

    def add_planning_result(self, result: dict):
        data = result.get("data", {})
        entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "num_tasks": result.get("num_tasks", data.get("num_tasks", "N/A")),
            "winner": result.get("winner", data.get("winner", "N/A")),
            "total_distance": result.get("total_distance", data.get("total_distance", "N/A")),
            "improvement": result.get("improvement_percentage", data.get("improvement_percentage", 0)),
            "algorithms": result.get("algorithms", data.get("algorithms", {})),
            "order": result.get("order", data.get("order", []))
        }
        self.planning_history.append(entry)

    def add_benchmark_result(self, result: dict):
        test_case = result.get("test_case", {})
        best = result.get("best", {})
        comparison = result.get("comparison", {})
        entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "num_nodes": test_case.get("num_nodes", "N/A"),
            "best_algorithm": best.get("algorithm", "N/A"),
            "best_distance": best.get("total_distance", "N/A"),
            "ranked": comparison.get("ranked_algorithms", []),
            "comparison": comparison.get("comparison", {}),
            "routes": result.get("routes", [])
        }
        self.benchmark_history.append(entry)

    def add_multi_node_result(self, result: dict):
        cross_analysis = result.get("cross_analysis", {})
        test_config = result.get("test_config", {})
        by_node = cross_analysis.get("by_node_count", {})
        
        node_summaries = []
        for num_nodes, data in sorted(by_node.items()):
            best_algo = data.get("best_algorithm", "N/A")
            ranking = data.get("ranking", [])
            node_summaries.append(f"{num_nodes}nodes:{best_algo}({' > '.join(ranking[:3])})")
        
        entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "node_counts": test_config.get("node_counts", []),
            "num_runs": test_config.get("num_runs", 0),
            "recommendations": cross_analysis.get("recommendations", {}),
            "by_node": by_node,
            "cross_analysis": cross_analysis,
            "node_results": result.get("node_results", {}),
            "summary": "; ".join(node_summaries) if node_summaries else "No data"
        }
        self.multi_node_history.append(entry)

    def get_context_summary(self) -> str:
        parts = []
        if self.planning_history:
            parts.append("[Planning History]")
            for i, e in enumerate(self.planning_history, 1):
                parts.append(f"{i}. Time:{e['timestamp']}, Delivery Points:{e['num_tasks']}, "
                           f"Best Algorithm:{e['winner']}, Total Distance:{e['total_distance']}m")
        if self.benchmark_history:
            parts.append("\n[Benchmark History]")
            for i, e in enumerate(self.benchmark_history, 1):
                parts.append(f"{i}. Time:{e['timestamp']}, Nodes:{e['num_nodes']}, "
                           f"Best Algorithm:{e['best_algorithm']}, Best Distance:{e['best_distance']}m")
        if self.multi_node_history:
            parts.append("\n[Multi-Node Benchmark History]")
            for i, e in enumerate(self.multi_node_history, 1):
                parts.append(f"{i}. Time:{e['timestamp']}, Nodes:{e['node_counts']}, "
                           f"Summary:{e['summary']}")
        return "\n".join(parts) if parts else "No historical planning data available."

    def get_latest_benchmark_result(self) -> dict:
        return self.benchmark_history[-1] if self.benchmark_history else None

    def get_latest_planning_result(self) -> dict:
        return self.planning_history[-1] if self.planning_history else None

    def get_latest_multi_node_result(self) -> dict:
        return self.multi_node_history[-1] if self.multi_node_history else None


class AgentClient:
    """Agent API Client"""

    TIMEOUT = 120
    LONG_TIMEOUT = 300
    HEALTH_TIMEOUT = 30

    def send_message(self, message: str, timeout: int = None) -> dict:
        if timeout is None:
            timeout = self.TIMEOUT
        try:
            resp = requests.post(AGENT_URL, json={"message": message}, timeout=timeout)
            return resp.json() if resp.status_code == 200 else {
                "success": False, "type": "error",
                "message": f"Service error: HTTP {resp.status_code}"
            }
        except requests.exceptions.ConnectionError:
            return {"success": False, "type": "error",
                    "message": "Cannot connect to Agent service, please ensure it's running"}
        except requests.exceptions.Timeout:
            return {"success": False, "type": "error", "message": "Request timed out, please try again later"}
        except Exception as e:
            return {"success": False, "type": "error", "message": f"Error occurred: {str(e)}"}

    def check_health(self) -> tuple:
        try:
            r = requests.get("http://localhost:5000/api/agent/health", timeout=self.HEALTH_TIMEOUT)
            return (r.status_code == 200, "online")
        except requests.exceptions.Timeout:
            return (False, "timeout")
        except:
            return (False, "offline")

    def check_tsp_health(self) -> tuple:
        try:
            r = requests.get(TSP_URL, timeout=self.HEALTH_TIMEOUT)
            return (r.status_code == 200, "online")
        except requests.exceptions.Timeout:
            return (False, "timeout")
        except:
            return (False, "offline")

    def check_tsp_ping(self) -> tuple:
        try:
            r = requests.get(TSP_PING_URL, timeout=5)
            return (r.status_code == 200, "online")
        except requests.exceptions.Timeout:
            return (False, "timeout")
        except:
            return (False, "offline")

    def check_benchmark_ping(self) -> tuple:
        try:
            r = requests.get(BENCHMARK_PING_URL, timeout=5)
            return (r.status_code == 200, "online")
        except requests.exceptions.Timeout:
            return (False, "timeout")
        except:
            return (False, "offline")


class NaturalLanguageProcessor:
    """Natural Language Command Processor"""

    BENCHMARK_PATTERNS = {
        "run_benchmark": [
            r"run.*?(\d+)",
            r"benchmark(\d+)",
            r"test(\d+)nodes?",
            r"algorithm.*benchmark",
            r"benchmark",
            r"运行.*?(\d+)",
            r"基准测试(\d+)",
            r"测试(\d+)个?节点",
            r"算法基准",
            r"基准测试",
        ],
        "export_result": [
            r"export.*result",
            r"save.*result",
            r"export",
            r"导出.*结果",
            r"导出基准测试",
            r"保存结果",
            r"导出",
        ],
        "send_sumo": [
            r"send.*sumo",
            r"visualize",
            r"sumo",
            r"发送到.*SUMO",
            r"发送到 sumo",
            r"可视化",
            r"苏某",
            r"发送到苏某",
        ],
        "compare_algorithms": [
            r"compare.*algorithm",
            r"algorithm.*compare",
            r"compare",
            r"对比算法",
            r"算法对比",
            r"比较算法",
        ],
        "analyze_history": [
            r"analyze.*history",
            r"history.*analyze",
            r"analyze",
            r"分析历史",
            r"分析.*结果",
            r"历史.*分析",
        ],
        "configure": [
            r"config.*algorithm",
            r"set.*param",
            r"param.*config",
            r"configure",
            r"配置.*算法",
            r"设置.*参数",
            r"参数.*配置",
            r"配置",
        ],
    }

    @classmethod
    def parse(cls, text: str) -> dict:
        """Parse natural language text and return command and parameters"""
        text_lower = text.lower()
        result = None

        for cmd, patterns in cls.BENCHMARK_PATTERNS.items():
            for pattern in patterns:
                if re.search(pattern, text_lower):
                    result = {"command": cmd, "nodes": None, "runs": None}
                    break
            if result:
                break

        if result and result["command"] == "run_benchmark":
            nodes_match = re.search(r"(\d+)", text)
            if nodes_match:
                result["nodes"] = int(nodes_match.group(1))
            runs_match = re.search(r"runs?(\d+)|(\d+)runs?|迭代(\d+)|(\d+)次迭代", text)
            if runs_match:
                result["runs"] = int(runs_match.group(1) or runs_match.group(2) or runs_match.group(3) or runs_match.group(4))

        return result if result else {}


class LogisticsUI:
    """Logistics Scheduling System UI"""

    USER_COLOR = "#4FC3F7"
    AGENT_COLOR = "#81C784"
    TASK_COLOR = "#F59E0B"
    ERROR_COLOR = "#EF4444"
    WARN_COLOR = "#F97316"
    SYSTEM_COLOR = "#808080"
    SIDEBAR_BG = "#1E293B"
    CONTENT_BG = "#0F172A"

    BENCHMARK_ALGORITHMS = ["nn", "ga", "sa", "aco"]

    DEFAULT_GA_PARAMS = {
        "population_size": ("Population Size", "100"),
        "max_generations": ("Max Generations", "300"),
        "crossover_rate": ("Crossover Rate", "0.85"),
        "mutation_rate": ("Mutation Rate", "0.15"),
        "elite_size": ("Elite Size", "5"),
        "tournament_size": ("Tournament Size", "5"),
    }

    DEFAULT_SA_PARAMS = {
        "initial_temp": ("Initial Temp", "10000"),
        "final_temp": ("Final Temp", "1"),
        "cooling_rate": ("Cooling Rate", "0.9995"),
        "iterations_per_temp": ("Iterations/Temp", "100"),
        "max_no_improve": ("Max No Improve", "500"),
    }

    DEFAULT_ACO_PARAMS = {
        "n_ants": ("Ants Count", "20"),
        "n_iterations": ("Iterations", "200"),
        "alpha": ("Pheromone Weight", "1.0"),
        "beta": ("Heuristic Weight", "2.0"),
        "rho": ("Evaporation Rate", "0.5"),
        "q0": ("Selection Param", "0.5"),
    }

    def __init__(self, root):
        self.root = root
        root.title("TSP Benchmarking System - AI Agent")
        root.geometry("1200x700")
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        self.agent_client = AgentClient()
        self.is_processing = False
        self.last_benchmark_result = None
        self.last_multi_node_result = None
        self.user_context = UserContext()
        self.last_export_result = None

        self.ga_params = {}
        self.sa_params = {}
        self.aco_params = {}
        self._chat_messages = []

        self._init_layout()
        self._check_services()
        self._start_periodic_check()

    def _start_periodic_check(self):
        """Start periodic service status check (every 15 seconds)"""
        self._periodic_check_id = None
        self._do_periodic_check()

    def _do_periodic_check(self):
        """Perform one periodic check"""
        self._check_services()
        self._periodic_check_id = self.root.after(15000, self._do_periodic_check)

    def _init_layout(self):
        self.main_frame = ctk.CTkFrame(self.root, fg_color=self.CONTENT_BG)
        self.main_frame.pack(fill="both", expand=True)
        self._init_sidebar()
        self._init_content()

    def _init_sidebar(self):
        self.sidebar = ctk.CTkFrame(self.main_frame, width=200, fg_color=self.SIDEBAR_BG)
        self.sidebar.pack(side="left", fill="y")

        ctk.CTkLabel(self.sidebar, text="TSP Benchmark", font=("Arial", 20, "bold")).pack(pady=20)

        status_frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        status_frame.pack(fill="x", padx=10, pady=10)

        self.agent_status_label = ctk.CTkLabel(status_frame, text="Agent: Checking...", font=("Arial", 11))
        self.agent_status_label.pack(anchor="w", pady=2)

        self.tsp_status_label = ctk.CTkLabel(status_frame, text="TSP: Checking...", font=("Arial", 11))
        self.tsp_status_label.pack(anchor="w", pady=2)

        self.benchmark_status_label = ctk.CTkLabel(status_frame, text="Benchmark: Checking...", font=("Arial", 11))
        self.benchmark_status_label.pack(anchor="w", pady=2)

        menu = [
            ("Chat", self._show_chat),
            ("Status", self._show_status),
            ("Config", self._show_config)
        ]
        for text, cmd in menu:
            ctk.CTkButton(self.sidebar, text=text, fg_color="transparent", hover_color="#334155",
                         corner_radius=0, height=40, command=cmd).pack(fill="x", pady=2)

        ctk.CTkLabel(self.sidebar, text="Commands:\nPlan 15 delivery points\nRun benchmark\nExport to SUMO",
                    font=("Arial", 10), text_color="#64748B", justify="left").pack(
                        side="bottom", pady=20, padx=10)

    def _init_content(self):
        self.content_frame = ctk.CTkFrame(self.main_frame, fg_color=self.CONTENT_BG)
        self.content_frame.pack(side="right", fill="both", expand=True, padx=10, pady=10)

        header = ctk.CTkFrame(self.content_frame, fg_color="transparent")
        header.pack(fill="x", pady=(0, 10))

        self.title_label = ctk.CTkLabel(header, text="Chat Interface", font=("Arial", 20, "bold"))
        self.title_label.pack(side="left")

        self.main_content = ctk.CTkFrame(self.content_frame, fg_color="transparent")
        self.main_content.pack(fill="both", expand=True)

        self._init_chat_area()
        self._init_info_area()

    def _init_chat_area(self):
        self.chat_frame = ctk.CTkFrame(self.main_content, fg_color="#1E293B", corner_radius=8)
        self.chat_frame.pack(side="left", fill="both", expand=True, padx=(0, 10))

        ctk.CTkLabel(self.chat_frame, text="AI Chat Area", font=("Arial", 14, "bold")).pack(anchor="w", padx=15, pady=10)

        self.chat_history = scrolledtext.ScrolledText(self.chat_frame, wrap="word", font=("Consolas", 11),
                                                     bg="#0F172A", fg="white", state="disabled", height=20)
        self.chat_history.pack(fill="both", expand=True, padx=15, pady=(0, 10))

        self._insert_message("=== Welcome to TSP Benchmarking System ===", self.SYSTEM_COLOR, is_system=True)
        self._insert_message("You can type commands like: 'Run 20-node benchmark', 'Export results', 'Send to SUMO'", self.SYSTEM_COLOR, is_system=True)

        self._init_quick_commands()

        input_frame = ctk.CTkFrame(self.chat_frame, fg_color="transparent")
        input_frame.pack(fill="x", padx=15, pady=(0, 10))

        self.input_text = ctk.CTkTextbox(input_frame, height=60, fg_color="#0F172A", text_color="white")
        self.input_text.pack(fill="x", pady=(0, 5))
        self.input_text.bind("<Return>", lambda e: self._on_send())
        self.input_text.bind("<Shift-Return>", lambda e: None)

        btn_frame = ctk.CTkFrame(input_frame, fg_color="transparent")
        btn_frame.pack(fill="x")

        self.send_btn = ctk.CTkButton(btn_frame, text="Send", command=self._on_send,
                                      fg_color="#3B82F6", hover_color="#2563EB", corner_radius=6, width=100)
        self.send_btn.pack(side="left", padx=(0, 10))

        ctk.CTkButton(btn_frame, text="Clear", command=self._clear_chat,
                      fg_color="#64748B", hover_color="#475569", corner_radius=6, width=100).pack(side="left", padx=(0, 10))

        self.status_indicator = ctk.CTkLabel(btn_frame, text="", font=("Arial", 10), text_color="#64748B")
        self.status_indicator.pack(side="right")

    def _create_quick_buttons(self, parent, commands: list, cmd_handler, color: str, hover_color: str):
        """Create quick button group"""
        btn_frame = ctk.CTkFrame(parent, fg_color="transparent")
        btn_frame.pack(fill="x")
        for display_text, command in commands:
            ctk.CTkButton(btn_frame, text=display_text, command=lambda c=command: cmd_handler(c),
                         fg_color=color, hover_color=hover_color, corner_radius=4, height=28,
                         font=("Arial", 10)).pack(side="left", padx=(0, 5), pady=2)
        return btn_frame

    def _init_quick_commands(self):
        quick_frame = ctk.CTkFrame(self.chat_frame, fg_color="transparent")
        quick_frame.pack(fill="x", padx=15, pady=(0, 5))

        ctk.CTkLabel(quick_frame, text="Quick Commands:", font=("Arial", 10), text_color="#64748B").pack(anchor="w", pady=(0, 5))

        planning_cmds = [
            ("Plan 10", "Plan optimal route for 10 delivery points"),
            ("Plan 15", "Plan optimal route for 15 delivery points"),
            ("Plan 20", "Plan optimal route for 20 delivery points"),
            ("Plan 30", "Plan optimal route for 30 delivery points")
        ]
        self._create_quick_buttons(quick_frame, planning_cmds, self._quick_send, "#334155", "#475569")

        benchmark_frame = ctk.CTkFrame(self.chat_frame, fg_color="transparent")
        benchmark_frame.pack(fill="x", padx=15, pady=(0, 5))
        ctk.CTkLabel(benchmark_frame, text="Benchmark:", font=("Arial", 10), text_color="#F59E0B").pack(anchor="w", pady=(0, 5))

        input_row = ctk.CTkFrame(benchmark_frame, fg_color="transparent")
        input_row.pack(fill="x", pady=(0, 5))

        ctk.CTkLabel(input_row, text="Nodes:", font=("Arial", 10), width=50).pack(side="left", padx=(0, 5))
        self.benchmark_nodes_entry = ctk.CTkEntry(input_row, width=60, placeholder_text="20")
        self.benchmark_nodes_entry.insert(0, "20")
        self.benchmark_nodes_entry.pack(side="left", padx=(0, 10))

        ctk.CTkLabel(input_row, text="Runs:", font=("Arial", 10), width=40).pack(side="left", padx=(0, 5))
        self.benchmark_runs_entry = ctk.CTkEntry(input_row, width=60, placeholder_text="1")
        self.benchmark_runs_entry.insert(0, "1")
        self.benchmark_runs_entry.pack(side="left", padx=(0, 10))

        ctk.CTkButton(input_row, text="Start Test", command=self._run_custom_benchmark,
                     fg_color="#F59E0B", hover_color="#D97706", width=80, height=28).pack(side="left")

        quick_row = ctk.CTkFrame(benchmark_frame, fg_color="transparent")
        quick_row.pack(fill="x")

        benchmark_cmds = [
            ("10 Nodes", "10"),
            ("20 Nodes", "20"),
            ("30 Nodes", "30"),
            ("Compare", "compare"),
        ]
        self._create_quick_buttons(quick_row, [(t, c) for t, c in benchmark_cmds],
                                   self._handle_quick_benchmark, "#B45309", "#D97706")

        multi_node_row = ctk.CTkFrame(benchmark_frame, fg_color="transparent")
        multi_node_row.pack(fill="x", pady=(5, 0))

        ctk.CTkButton(multi_node_row, text="Multi-Node Test(20/30/40/50)", command=self._run_multi_node_benchmark,
                     fg_color="#7C3AED", hover_color="#6D28D9", width=180, height=28).pack(side="left", padx=(0, 10))
        ctk.CTkButton(multi_node_row, text="Export Multi-Node", command=self._export_multi_node_result,
                     fg_color="#8B5CF6", hover_color="#7C3AED", width=120, height=28).pack(side="left")

        action_frame = ctk.CTkFrame(self.chat_frame, fg_color="transparent")
        action_frame.pack(fill="x", padx=15, pady=(0, 5))
        ctk.CTkLabel(action_frame, text="Actions:", font=("Arial", 10), text_color="#10B981").pack(anchor="w", pady=(0, 5))

        action_cmds = [
            ("Export Result", "export_result"),
            ("Send to SUMO", "send_sumo"),
            ("Analyze History", "analyze_history"),
            ("Open Config", "configure"),
        ]
        self._create_quick_buttons(action_frame, action_cmds, self._handle_action_command, "#059669", "#047857")

    def _quick_send(self, command: str):
        if self.is_processing:
            return
        self._insert_message(f"[Me] {command}", self.USER_COLOR)
        self._set_processing(True, "Processing...")
        threading.Thread(target=self._process_message, args=(command,), daemon=True).start()

    def _handle_quick_benchmark(self, nodes: str):
        """Handle quick benchmark button"""
        if nodes == "compare":
            self._run_quick_benchmark_compare()
        else:
            try:
                num_nodes = int(nodes)
                num_runs = int(self.benchmark_runs_entry.get()) if self.benchmark_runs_entry.get() else 1
                self._run_benchmark_with_params(num_nodes, num_runs)
            except ValueError:
                self._insert_message(f"[System] Invalid node count: {nodes}", self.ERROR_COLOR)

    def _run_custom_benchmark(self):
        """Run custom benchmark"""
        try:
            num_nodes = int(self.benchmark_nodes_entry.get()) if self.benchmark_nodes_entry.get() else 20
            num_runs = int(self.benchmark_runs_entry.get()) if self.benchmark_runs_entry.get() else 1
            num_nodes = max(5, min(num_nodes, 50))
            num_runs = max(1, min(num_runs, 10))
            self._run_benchmark_with_params(num_nodes, num_runs)
        except ValueError:
            self._insert_message("[System] Please enter valid numbers", self.ERROR_COLOR)

    def _run_benchmark_with_params(self, num_nodes: int, num_runs: int):
        """Run benchmark with specified parameters"""
        self._insert_message(f"[System] Running {num_nodes}-node benchmark ({num_runs} runs)...", self.TASK_COLOR)
        self._set_processing(True, "Benchmarking...")
        threading.Thread(target=self._execute_benchmark_with_params,
                       args=(num_nodes, num_runs), daemon=True).start()

    def _execute_benchmark_with_params(self, num_nodes: int, num_runs: int):
        """Execute benchmark (background thread)"""
        self._run_benchmark_request(
            {"num_nodes": num_nodes, "algorithms": self.BENCHMARK_ALGORITHMS, "num_runs": num_runs},
            lambda r: self._display_benchmark_result_with_params(r, num_nodes, num_runs),
            timeout=180 * num_runs
        )

    def _display_benchmark_result_with_params(self, result: dict, num_nodes: int, num_runs: int):
        """Display benchmark result with parameters"""
        self.user_context.add_benchmark_result(result)
        self.last_benchmark_result = result
        lines = ["=" * 60, f"📊 Benchmark Result (Nodes:{num_nodes}, Runs:{num_runs})", "=" * 60,
                f"\n🎯 Test Config:\n   Node Count: {num_nodes}\n   Runs: {num_runs}",
                f"\n📈 Algorithm Ranking:\n" + "-" * 60]
        medals = ["🥇", "🥈", "🥉", "  "]
        comparison = result.get("comparison", {})
        for rank, algo in enumerate(comparison.get("ranked_algorithms", []), 1):
            algo_data = comparison.get("comparison", {}).get(algo, {})
            if not algo_data:
                continue
            medal = medals[rank - 1] if rank <= 3 else "  "
            lines.extend([f"\n{medal} {rank}. {algo_data.get('algorithm', algo)}",
                         f"   Distance: {algo_data.get('mean_distance', 0):.2f}m",
                         f"   Time: {algo_data.get('mean_time', 0) * 1000:.2f}ms",
                         f"   Stability: {algo_data.get('stability_score', 0):.2%}"])
        best = result.get("best", {})
        lines.extend(["\n" + "=" * 60, f"🏆 Best Algorithm: {best.get('algorithm', 'N/A')}",
                     f"   Best Distance: {best.get('total_distance', 0):.2f}m", "=" * 60])
        self._insert_message("\n".join(lines), self.TASK_COLOR)
        latest = self.user_context.get_latest_benchmark_result()
        if latest and latest.get("routes"):
            self._update_aux_info_with_benchmark(latest)

    def _handle_action_command(self, command: str):
        """Handle quick action commands"""
        if command == "analyze_history":
            self._analyze_user_context()
        elif command == "export_result":
            self._export_last_result()
        elif command == "send_sumo":
            self._send_to_sumo()
        elif command == "compare_algorithms":
            self._run_quick_benchmark_compare()
        elif command == "configure":
            self._show_config()
        elif command == "run_benchmark":
            self._run_quick_benchmark(20)
        elif command.startswith("run_benchmark:"):
            parts = command.split(":")
            if len(parts) == 2:
                try:
                    num_nodes = int(parts[1])
                    self._run_quick_benchmark(num_nodes)
                except ValueError:
                    self._insert_message(f"[System] Invalid node count: {parts[1]}", self.ERROR_COLOR)

    def _on_send(self):
        """Send message and process natural language commands"""
        if self.is_processing:
            return
        user_input = self.input_text.get("1.0", "end").strip()
        if not user_input:
            self._insert_message("Please enter valid content before sending!", self.ERROR_COLOR)
            return

        self._insert_message(f"[Me] {user_input}", self.USER_COLOR)
        self.input_text.delete("1.0", "end")

        commands = NaturalLanguageProcessor.parse(user_input)
        if commands:
            self._process_natural_language_commands(commands)
        else:
            self._set_processing(True, "Processing...")
            threading.Thread(target=self._process_message, args=(user_input,), daemon=True).start()

    def _process_natural_language_commands(self, parsed: dict):
        """Process parsed natural language commands"""
        cmd = parsed.get("command")
        if not cmd:
            return

        if cmd == "run_benchmark":
            nodes = parsed.get("nodes", 20)
            runs = parsed.get("runs", 1)
            self._run_benchmark_with_params(nodes, runs)
        elif cmd == "export_result":
            self._export_last_result()
        elif cmd == "send_sumo":
            self._send_to_sumo()
        elif cmd == "configure":
            self.root.after(100, self._show_config)
        elif cmd == "analyze_history":
            self.root.after(100, self._analyze_user_context)
        elif cmd == "compare_algorithms":
            self._run_quick_benchmark_compare()

    def _run_quick_benchmark(self, num_nodes: int):
        self._insert_message(f"[System] Running {num_nodes}-node benchmark...", self.TASK_COLOR)
        self._set_processing(True, "Benchmarking...")
        threading.Thread(target=self._execute_quick_benchmark, args=(num_nodes,), daemon=True).start()

    def _execute_quick_benchmark(self, num_nodes: int):
        self._run_benchmark_request(
            {"num_nodes": num_nodes, "algorithms": self.BENCHMARK_ALGORITHMS, "num_runs": 1},
            self._display_benchmark_result, timeout=180
        )

    def _run_quick_benchmark_compare(self):
        self._insert_message("[System] Running multi-algorithm comparison test (3 runs)...", self.TASK_COLOR)
        self._set_processing(True, "Comparing...")
        threading.Thread(target=self._execute_benchmark_compare, daemon=True).start()

    def _execute_benchmark_compare(self):
        self._run_benchmark_request(
            {"num_nodes": 20, "algorithms": self.BENCHMARK_ALGORITHMS, "num_runs": 3},
            self._display_benchmark_compare_result, timeout=300
        )

    def _run_benchmark_request(self, payload: dict, success_handler, timeout: int = 300):
        """Execute benchmark request"""
        try:
            resp = requests.post(BENCHMARK_URL, json=payload, timeout=timeout)
            if resp.status_code == 200:
                result = resp.json()
                if result.get("success"):
                    self.root.after(0, lambda: success_handler(result))
                else:
                    self.root.after(0, lambda: self._insert_message(
                        f"[System] Benchmark failed: {result.get('message', 'Unknown')}", self.ERROR_COLOR))
            else:
                self.root.after(0, lambda: self._insert_message(
                    f"[System] Benchmark request failed: HTTP {resp.status_code}", self.ERROR_COLOR))
        except requests.exceptions.ConnectionError:
            self.root.after(0, lambda: self._insert_message(
                "[System] Cannot connect to benchmark service (port 5002)", self.ERROR_COLOR))
        except Exception as e:
            self.root.after(0, lambda: self._insert_message(
                f"[System] Benchmark error: {str(e)}", self.ERROR_COLOR))
        finally:
            self.root.after(0, lambda: self._set_processing(False, ""))

    def _display_benchmark_result(self, result: dict):
        self.user_context.add_benchmark_result(result)
        self.last_benchmark_result = result
        formatted = self._format_benchmark_ui(result)
        self._insert_message(f"[Benchmark Result]\n{formatted}", self.TASK_COLOR)
        latest = self.user_context.get_latest_benchmark_result()
        if latest and latest.get("routes"):
            self._update_aux_info_with_benchmark(latest)

    def _display_benchmark_compare_result(self, result: dict):
        self.user_context.add_benchmark_result(result)
        self.last_benchmark_result = result
        comparison = result.get("comparison", {})
        ranked = comparison.get("ranked_algorithms", [])
        comp_data = comparison.get("comparison", {})
        medals = ["🥇", "🥈", "🥉"]

        lines = ["[Algorithm Comparison]", "-" * 40]
        for rank, algo_id in enumerate(ranked, 1):
            algo_info = comp_data.get(algo_id, {})
            medal = medals[rank - 1] if rank <= 3 else "  "
            lines.append(f"{medal} Rank {rank}: {algo_info.get('algorithm', algo_id)}\n"
                        f"   Mean Distance: {algo_info.get('mean_distance', 0):.2f}m\n"
                        f"   Mean Time: {algo_info.get('mean_time', 0) * 1000:.2f}ms\n"
                        f"   Stability: {algo_info.get('stability_score', 0):.2%}")
        best = result.get("best", {})
        lines.extend(["-" * 40, f"🏆 Best Algorithm: {best.get('algorithm', 'N/A')}"])
        self._insert_message("\n".join(lines), self.TASK_COLOR)

    def _export_last_result(self):
        """Export last benchmark result"""
        if not self.last_benchmark_result:
            self._insert_message("[System] No benchmark result to export, please run benchmark first", self.WARN_COLOR)
            return
        self._insert_message("[System] Exporting benchmark result...", self.TASK_COLOR)
        self._set_processing(True, "Exporting...")
        threading.Thread(target=self._do_export, daemon=True).start()

    def _do_export(self):
        try:
            resp = requests.post("http://localhost:5002/api/benchmark/export",
                               json={"result": self.last_benchmark_result, "formats": ["json", "csv", "text"]},
                               timeout=30)
            if resp.status_code == 200:
                result = resp.json()
                files = result.get("exported_files", {})
                msg = "[Export Completed]\n"
                for fmt, path in files.items():
                    msg += f"  {fmt}: {path}\n"
                self.last_export_result = files
                self.root.after(0, lambda: self._insert_message(msg, self.AGENT_COLOR))
            else:
                self.root.after(0, lambda: self._insert_message(
                    f"[System] Export failed: HTTP {resp.status_code}", self.ERROR_COLOR))
        except Exception as e:
            self.root.after(0, lambda: self._insert_message(
                f"[System] Export error: {str(e)}", self.ERROR_COLOR))
        finally:
            self.root.after(0, lambda: self._set_processing(False, ""))

    def _run_multi_node_benchmark(self):
        """Run multi-node benchmark"""
        self._insert_message("[System] Starting multi-node benchmark (20/30/40/50 nodes, 2 runs each)...", self.TASK_COLOR)
        self._set_processing(True, "Multi-node testing...")
        threading.Thread(target=self._do_multi_node_benchmark, daemon=True).start()

    def _do_multi_node_benchmark(self):
        try:
            resp = requests.post("http://localhost:5002/api/benchmark/multi_node",
                               json={
                                   "node_counts": [20, 30, 40, 50],
                                   "algorithms": ["nn", "ga", "sa", "aco"],
                                   "num_runs": 2
                               },
                               timeout=600)
            if resp.status_code == 200:
                result = resp.json()
                if result.get("success"):
                    self.last_multi_node_result = result
                    self.user_context.add_multi_node_result(result)
                    self.root.after(0, lambda: self._display_multi_node_result(result))
                else:
                    self.root.after(0, lambda: self._insert_message(
                        f"[System] Multi-node test failed: {result.get('message', 'Unknown')}", self.ERROR_COLOR))
            else:
                self.root.after(0, lambda: self._insert_message(
                    f"[System] Multi-node test request failed: HTTP {resp.status_code}", self.ERROR_COLOR))
        except Exception as e:
            self.root.after(0, lambda: self._insert_message(
                f"[System] Multi-node test error: {str(e)}", self.ERROR_COLOR))
        finally:
            self.root.after(0, lambda: self._set_processing(False, ""))

    def _display_multi_node_result(self, result: dict):
        cross_analysis = result.get("cross_analysis", {})
        recommendations = cross_analysis.get("recommendations", {})
        node_results = result.get("node_results", {})

        lines = ["=" * 60]
        lines.append("📊 Multi-Node Benchmark Result")
        lines.append("=" * 60)
        lines.append(f"\nTested Nodes: 20, 30, 40, 50")
        lines.append(f"Runs per Group: 5")

        lines.append("\n" + "-" * 60)
        lines.append("📈 Algorithm Recommendations (by node range)")
        lines.append("-" * 60)

        for size_name, rec in recommendations.items():
            range_str = rec.get("range", "N/A")
            recommended = rec.get("recommended", [])
            reason = rec.get("reason", "")
            lines.append(f"\n[{size_name.upper()}] Node Range: {range_str}")
            if recommended:
                lines.append(f"  ★ Recommended: {', '.join(recommended)}")
            if reason:
                lines.append(f"  Reason: {reason}")

        lines.append("\n" + "-" * 60)
        lines.append("📋 Best Algorithm per Node Count")
        lines.append("-" * 60)

        by_node = cross_analysis.get("by_node_count", {})
        for num_nodes in sorted(by_node.keys()):
            data = by_node[num_nodes]
            best = data.get("best_algorithm", "N/A")
            ranking = data.get("ranking", [])
            lines.append(f"\n{num_nodes} Nodes: Best={best}")
            if ranking:
                lines.append(f"  Ranking: {' > '.join(ranking[:3])}")

        lines.append("\n" + "=" * 60)
        self._insert_message("\n".join(lines), self.TASK_COLOR)

    def _export_multi_node_result(self):
        """Export multi-node test result"""
        if not self.last_multi_node_result:
            self._insert_message("[System] No multi-node result to export, please run multi-node test first", self.WARN_COLOR)
            return
        self._insert_message("[System] Exporting multi-node test result...", self.TASK_COLOR)
        self._set_processing(True, "Exporting...")
        threading.Thread(target=self._do_export_multi_node, daemon=True).start()

    def _do_export_multi_node(self):
        try:
            if not self.last_multi_node_result:
                self.root.after(0, lambda: self._insert_message(
                    "[System] No multi-node result available", self.WARN_COLOR))
                return
                
            resp = requests.post("http://localhost:5002/api/benchmark/multi_node/export",
                               json={"result": self.last_multi_node_result, "formats": ["json", "csv", "text"]},
                               timeout=300)
            if resp.status_code == 200:
                result = resp.json()
                if result.get("success"):
                    files = result.get("exported_files", {})
                    if files:
                        msg = "📥 [Multi-node Test Export Completed]\n\n"
                        msg += "Exported files:\n"
                        for fmt, path in files.items():
                            msg += f"  • {fmt}: {path}\n"
                    else:
                        msg = "📥 [Multi-node Test Export Completed]\n\nNo files were exported."
                    self.root.after(0, lambda m=msg: self._insert_message(m, self.AGENT_COLOR))
                else:
                    self.root.after(0, lambda msg=result.get('message', 'Unknown error'): self._insert_message(
                        f"[System] Export failed: {msg}", self.ERROR_COLOR))
            else:
                self.root.after(0, lambda code=resp.status_code: self._insert_message(
                    f"[System] Export failed: HTTP {code}", self.ERROR_COLOR))
        except requests.exceptions.Timeout:
            self.root.after(0, lambda: self._insert_message(
                "[System] Export timeout, please try again", self.ERROR_COLOR))
        except requests.exceptions.ConnectionError:
            self.root.after(0, lambda: self._insert_message(
                "[System] Cannot connect to benchmark service", self.ERROR_COLOR))
        except Exception as e:
            self.root.after(0, lambda err=str(e): self._insert_message(
                f"[System] Export error: {err}", self.ERROR_COLOR))
        finally:
            self.root.after(0, lambda: self._set_processing(False, ""))

    def _send_to_sumo(self):
        """Send result to SUMO visualization (supports normal benchmark and multi-node test)"""
        if self.last_benchmark_result:
            self._insert_message("[System] Sending benchmark result to SUMO...", self.TASK_COLOR)
            self._set_processing(True, "Sending...")
            threading.Thread(target=self._do_send_sumo, args=(self.last_benchmark_result,), daemon=True).start()
        elif self.last_multi_node_result:
            self._insert_message("[System] Sending multi-node test best result to SUMO...", self.TASK_COLOR)
            self._set_processing(True, "Sending...")
            threading.Thread(target=self._do_send_sumo_from_multi_node, daemon=True).start()
        else:
            self._insert_message("[System] No result to send to SUMO, please run benchmark or multi-node test first", self.WARN_COLOR)

    def _do_send_sumo(self, benchmark_result):
        try:
            import zmq, time
            winner_algo = benchmark_result.get("best", {}).get("algorithm", "")
            routes = benchmark_result.get("routes", [])

            best_route = None
            for route in routes:
                if route.get("algorithm", "") == winner_algo:
                    best_route = route
                    break

            if not best_route and routes:
                best_route = routes[0]

            if not best_route:
                self.root.after(0, lambda: self._insert_message(
                    "[System] No route data to send", self.WARN_COLOR))
                self.root.after(0, lambda: self._set_processing(False, ""))
                return

            algo_colors = {
                "Nearest Neighbor": [255, 255, 0, 255],
                "Genetic": [0, 255, 0, 255],
                "Simulated Annealing": [255, 0, 255, 255],
                "Ant Colony": [0, 255, 255, 255]
            }
            color = next((c for k, c in algo_colors.items() if k in winner_algo), [255, 255, 255, 255])

            ctx = zmq.Context()
            socket = ctx.socket(zmq.PUSH)
            socket.connect("tcp://localhost:5555")

            socket.send_json({
                "route_id": f"benchmark_{int(time.time())}",
                "routes": [{
                    "algorithm": best_route.get("algorithm", winner_algo),
                    "order": best_route.get("order", []),
                    "total_distance": best_route.get("total_distance", 0),
                    "color": color
                }],
                "winner": winner_algo
            })
            socket.close()
            ctx.term()
            self.root.after(0, lambda: self._insert_message(
                f"✅ [SUMO] Best route sent!\nAlgorithm: {winner_algo}\nDistance: {best_route.get('total_distance', 0):.2f}m\nNodes: {len(best_route.get('order', []))}",
                self.AGENT_COLOR))
        except Exception as e:
            self.root.after(0, lambda: self._insert_message(
                f"[System] Failed to send to SUMO: {str(e)}", self.ERROR_COLOR))
        finally:
            self.root.after(0, lambda: self._set_processing(False, ""))

    def _do_send_sumo_from_multi_node(self):
        """Extract best route from multi-node test result and send to SUMO"""
        try:
            import zmq, time
            
            multi_result = self.last_multi_node_result
            node_results = multi_result.get("node_results", {})
            
            best_overall = None
            best_distance = float('inf')
            best_algo = ""
            
            for num_nodes, result in node_results.items():
                if result.get("best"):
                    dist = result["best"].get("total_distance", float('inf'))
                    if dist < best_distance:
                        best_distance = dist
                        best_overall = result["best"]
                        best_algo = result["best"].get("algorithm", "")
            
            if not best_overall:
                self.root.after(0, lambda: self._insert_message(
                    "[System] No valid route data found in multi-node test results", self.WARN_COLOR))
                self.root.after(0, lambda: self._set_processing(False, ""))
                return
            
            algo_colors = {
                "Nearest Neighbor": [255, 255, 0, 255],
                "Genetic": [0, 255, 0, 255],
                "Simulated Annealing": [255, 0, 255, 255],
                "Ant Colony": [0, 255, 255, 255]
            }
            color = next((c for k, c in algo_colors.items() if k in best_algo), [255, 255, 255, 255])

            ctx = zmq.Context()
            socket = ctx.socket(zmq.PUSH)
            socket.connect("tcp://localhost:5555")

            socket.send_json({
                "route_id": f"multi_node_{int(time.time())}",
                "routes": [{
                    "algorithm": best_algo,
                    "order": best_overall.get("order", []),
                    "total_distance": best_distance,
                    "color": color
                }],
                "winner": best_algo,
                "source": "multi_node_benchmark"
            })
            socket.close()
            ctx.term()
            self.root.after(0, lambda: self._insert_message(
                f"✅ [SUMO] Multi-node test best route sent!\nAlgorithm: {best_algo}\nDistance: {best_distance:.2f}m\nNodes: {len(best_overall.get('order', []))}",
                self.AGENT_COLOR))
        except Exception as e:
            self.root.after(0, lambda: self._insert_message(
                f"[System] Failed to send multi-node test result to SUMO: {str(e)}", self.ERROR_COLOR))
        finally:
            self.root.after(0, lambda: self._set_processing(False, ""))

    ANALYSIS_PROMPT_TEMPLATE = """You are an algorithm analysis expert for logistics scheduling systems. Please analyze the following benchmark history data and evaluate algorithm performance by node count ranges.

## Analysis Requirements

Please output the analysis report in the following format:

### 1. Benchmark Overview
- Total single-node benchmark tests: X
- Total multi-node benchmark tests: X
- Node count range: X-X
- Algorithms covered: Algorithm 1, Algorithm 2...

### 2. Multi-Node Test Analysis (Priority)
For multi-node test results, analyze:
- Best algorithm recommendations for each node range (small/medium/large)
- Consistency of algorithm performance across different node counts
- Any patterns in algorithm superiority

### 3. Analysis by Node Count Range
Please analyze in five ranges: 0-9 nodes, 10-19 nodes, 20-29 nodes, 30-39 nodes, 40-50 nodes:

**[X-X Node Range]** (X tests)
- Test details:
  - Algorithm A: Won X times, Win rate X%, Avg distance Xm
  - Algorithm B: Won X times, Win rate X%, Avg distance Xm
- Analysis: Algorithm performance characteristics in this range...

### 4. Algorithm Strengths and Weaknesses Analysis
- **Algorithm A**:
  - Strengths: ...
  - Weaknesses: ...
  - Suitable scenarios: ...
- **Algorithm B**: Same format...

### 5. Comprehensive Recommendations
| Scenario | Recommended Algorithm | Reason |
|----------|---------------------|--------|
| Nodes <10 | Algorithm X | ... |
| Nodes 10-20 | Algorithm X | ... |
| ... | ... | ... |

### 6. Suggestions
Based on historical data (especially multi-node test results), provide X specific optimization suggestions...

## Historical Data:
{historical_data}

Please analyze based on the above data, maintaining a professional and concise style."""

    def _analyze_user_context(self):
        summary = self.user_context.get_context_summary()
        if summary == "No historical planning data available.":
            self._insert_message("[System] No historical data available for analysis", self.SYSTEM_COLOR)
            return
        self._insert_message(f"[System] Calling AI to analyze historical data...", self.TASK_COLOR)
        self._set_processing(True, "Analyzing...")
        threading.Thread(target=self._perform_llm_analysis, daemon=True).start()

    def _perform_llm_analysis(self):
        """Analyze historical data using Benchmark API"""
        try:
            # PassLLM
            self.root.after(0, lambda: self._insert_message(
                "[System] Analyzing historical benchmark data...", self.SYSTEM_COLOR))
            
            response = requests.post(
                BENCHMARK_ANALYZE_URL,
                json={"save_report": True},
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                if result.get("success"):
                    analysis = result.get("analysis", {})
                    interval_analysis = analysis.get("interval_analysis", {})
                    
                    # Analyze report
                    report_lines = [
                        "╔══════════════════════════════════════════════════════════╗",
                        "║           📊 Historical Benchmark Analysis Report        ║",
                        "╠══════════════════════════════════════════════════════════╣",
                        f"║  Total Records: {analysis.get('record_count', 0)}                                    ║",
                        "╠══════════════════════════════════════════════════════════╣",
                        "║  Performance by Node Interval:                           ║",
                        "╠══════════════════════════════════════════════════════════╣"
                    ]
                    
                    for interval in sorted(intervals := interval_analysis.keys()):
                        stats = interval_analysis[interval]
                        best_algo = stats.get('best_algorithm', 'N/A')
                        report_lines.append(f"║  • Interval {interval}: Best Algorithm = {best_algo:10} ║")
                    
                    report_lines.extend([
                        "╠══════════════════════════════════════════════════════════╣",
                        "║  💡 Recommendations:                                     ║",
                        "╠══════════════════════════════════════════════════════════╣",
                        "║  • Small scale (20-29 nodes): Use Nearest Neighbor       ║",
                        "║  • Medium scale (30-39 nodes): Use Ant Colony           ║",
                        "║  • Large scale (40+ nodes): Use Simulated Annealing     ║",
                        "╚══════════════════════════════════════════════════════════╝"
                    ])
                    
                    report_text = "\n".join(report_lines)
                    
                    self.root.after(0, lambda: self._insert_message(
                        f"[Historical Analysis Report]\n\n{report_text}", self.AGENT_COLOR))
                else:
                    self.root.after(0, lambda: self._insert_message(
                        f"[System] Analysis failed: {result.get('message', 'Unknown error')}", 
                        self.ERROR_COLOR))
            else:
                self.root.after(0, lambda: self._insert_message(
                    f"[System] Analysis failed: HTTP {response.status_code}", self.ERROR_COLOR))
                
        except requests.exceptions.Timeout:
            self.root.after(0, lambda: self._insert_message(
                "[System] Analysis timeout, please try again later", self.ERROR_COLOR))
        except Exception as e:
            self.root.after(0, lambda: self._insert_message(
                f"[System] Analysis failed: {str(e)}", self.ERROR_COLOR))
        finally:
            self.root.after(0, lambda: self._set_processing(False, ""))

    def _update_aux_info_with_benchmark(self, data: dict):
        self.aux_info.config(state="normal")
        self.aux_info.delete("1.0", "end")
        medals = ["🥇", "🥈", "🥉", "  "]
        lines = ["=== Benchmark Result ===", "",
                f"Node Count: {data.get('num_nodes', 'N/A')}",
                f"Best Algorithm: {data.get('best_algorithm', 'N/A')}", ""]
        for rank, algo_id in enumerate(data.get("ranked", []), 1):
            algo_info = data.get("comparison", {}).get(algo_id, {})
            lines.extend([f"{medals[rank-1]} {rank}. {algo_info.get('algorithm', algo_id)}",
                         f"   Distance: {algo_info.get('mean_distance', 0):.2f}m",
                         f"   Stability: {algo_info.get('stability_score', 0):.2%}", ""])
        self.aux_info.insert("1.0", "\n".join(lines))
        self.aux_info.config(state="disabled")

    def _init_info_area(self):
        self.info_frame = ctk.CTkFrame(self.main_content, width=300, fg_color="#1E293B", corner_radius=8)
        self.info_frame.pack(side="right", fill="y")
        ctk.CTkLabel(self.info_frame, text="Task Info", font=("Arial", 14, "bold")).pack(anchor="w", padx=15, pady=10)
        self.aux_info = scrolledtext.ScrolledText(self.info_frame, wrap="word", font=("Consolas", 10),
                                                  bg="#0F172A", fg="white", state="disabled", height=28)
        self.aux_info.pack(fill="both", expand=True, padx=15, pady=(0, 15))
        self._insert_aux_info("=== System Info ===\nWaiting for tasks...\n")

    def _check_services(self):
        def check():
            agent_ok, agent_status = self.agent_client.check_health()
            tsp_ok, tsp_status = self.agent_client.check_tsp_ping()
            benchmark_ok, benchmark_status = self.agent_client.check_benchmark_ping()
            self.root.after(0, lambda: self._update_status_ui(agent_ok, agent_status, tsp_ok, tsp_status, benchmark_ok, benchmark_status))
        threading.Thread(target=check, daemon=True).start()

    def _update_status_ui(self, agent_ok: bool, agent_status: str, tsp_ok: bool, tsp_status: str, benchmark_ok: bool = False, benchmark_status: str = "offline"):
        agent_text = "Agent: Online ✅" if agent_ok else ("Agent: Busy ⏳" if agent_status == "timeout" else "Agent: Offline ❌")
        agent_color = "#22C55E" if agent_ok else ("#EAB308" if agent_status == "timeout" else "#EF4444")
        self.agent_status_label.configure(text=agent_text, text_color=agent_color)

        tsp_text = "TSP: Online ✅" if tsp_ok else ("TSP: Busy ⏳" if tsp_status == "timeout" else "TSP: Offline ❌")
        tsp_color = "#22C55E" if tsp_ok else ("#EAB308" if tsp_status == "timeout" else "#EF4444")
        self.tsp_status_label.configure(text=tsp_text, text_color=tsp_color)

        benchmark_text = "Benchmark: Online ✅" if benchmark_ok else ("Benchmark: Busy ⏳" if benchmark_status == "timeout" else "Benchmark: Offline ❌")
        benchmark_color = "#22C55E" if benchmark_ok else ("#EAB308" if benchmark_status == "timeout" else "#EF4444")
        self.benchmark_status_label.configure(text=benchmark_text, text_color=benchmark_color)

    def _insert_message(self, content: str, color: str, is_system: bool = False):
        self._chat_messages.append((content, color, is_system))
        if hasattr(self, 'chat_history') and self.chat_history.winfo_exists():
            self.chat_history.config(state="normal")
            tag = "system" if is_system else "message"
            prefix = f"{content}\n\n" if is_system else f"[{datetime.now().strftime('%H:%M:%S')}] {content}\n\n"
            self.chat_history.insert("end", prefix, tag)
            self.chat_history.tag_config(tag, foreground=color, justify="center" if is_system else "left")
            self.chat_history.see("end")
            self.chat_history.config(state="disabled")

    def _restore_chat_display(self):
        """Restore chat display history"""
        if hasattr(self, 'chat_history') and self.chat_history.winfo_exists():
            self.chat_history.config(state="normal")
            self.chat_history.delete("1.0", "end")
            for content, color, is_system in self._chat_messages:
                tag = "system" if is_system else "message"
                prefix = f"{content}\n\n" if is_system else f"[{datetime.now().strftime('%H:%M:%S')}] {content}\n\n"
                self.chat_history.insert("end", prefix, tag)
                self.chat_history.tag_config(tag, foreground=color, justify="center" if is_system else "left")
            self.chat_history.see("end")
            self.chat_history.config(state="disabled")

    def _insert_aux_info(self, content: str):
        self.aux_info.config(state="normal")
        self.aux_info.insert("end", f"{content}\n")
        self.aux_info.see("end")
        self.aux_info.config(state="disabled")

    def _process_message(self, message: str, timeout: int = None):
        try:
            result = self.agent_client.send_message(message, timeout)
            self.root.after(0, lambda: self._handle_response(result))
        except Exception as e:
            self.root.after(0, lambda: self._handle_response({
                "success": False,
                "type": "error",
                "message": f"Processing error: {str(e)}"
            }))

    def _handle_response(self, result: dict):
        self._set_processing(False, "")
        if result.get("success"):
            msg_type = result.get("type", "chat")
            message = result.get("message", "")
            if msg_type == "task":
                self._insert_message(f"[System]\n{message}", self.TASK_COLOR)
                self._update_task_info(result.get("data", {}))
                self.user_context.add_planning_result(result)
            else:
                self._insert_message(f"[Assistant] {message}", self.AGENT_COLOR)
        else:
            self._insert_message(f"[Error] {result.get('message', 'Unknown error')}", self.ERROR_COLOR)

    def _update_task_info(self, data: dict):
        self.aux_info.config(state="normal")
        self.aux_info.delete("1.0", "end")
        algorithms = data.get("algorithms", {})
        nn = algorithms.get("nearest_neighbor", {})
        ga = algorithms.get("genetic", {})
        winner = data.get("winner", "N/A")
        improvement = data.get("improvement_percentage", 0)
        info = (f"=== Latest Task Result ===\n\n[Basic Info]\n"
               f"  Delivery Points: {data.get('num_tasks', 'N/A')}\n  Recommended Algorithm: {winner}\n\n"
               f"[Algorithm Comparison]\n  ┌─────────────────┬──────────────┬──────────────┐\n"
               f"  │     Metric      │  NN+2-opt   │     GA      │\n"
               f"  ├─────────────────┼──────────────┼──────────────┤\n"
               f"  │   Distance(m)   │  {nn.get('total_distance', 'N/A'):>10}  │  {ga.get('total_distance', 'N/A'):>10}  │\n"
               f"  │   Time(sec)     │  {nn.get('compute_time', 'N/A'):>10}  │  {ga.get('compute_time', 'N/A'):>10}  │\n"
               f"  └─────────────────┴──────────────┴──────────────┘\n\n"
               f"[Best Result]\n  Algorithm: {winner}\n  Improvement: {improvement:.1f}%\n"
               f"  Total Distance: {data.get('total_distance', 'N/A')}m\n  Compute Time: {data.get('compute_time', 'N/A')}s\n\n"
               f"[Route Nodes]\n  Total {len(data.get('order', []))} nodes\n\n"
               f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        self.aux_info.insert("1.0", info)
        self.aux_info.config(state="disabled")

    def _set_processing(self, processing: bool, text: str = ""):
        self.is_processing = processing
        self.send_btn.configure(state="disabled" if processing else "normal",
                               text="Processing..." if processing else "Send")
        self.status_indicator.configure(text=text)

    def _clear_chat(self):
        self._chat_messages = []
        self.chat_history.config(state="normal")
        self.chat_history.delete("1.0", "end")
        self._insert_message("=== Chat history cleared ===", self.SYSTEM_COLOR, is_system=True)
        self.chat_history.config(state="disabled")

    def _show_view(self, title: str, content_func):
        for w in self.main_content.winfo_children():
            w.destroy()
        self.title_label.configure(text=title)
        content_func()

    def _show_chat(self):
        for w in self.main_content.winfo_children():
            w.destroy()
        self.title_label.configure(text="Chat Interface")
        self._init_chat_area()
        self._init_info_area()
        self._restore_chat_display()

    def _show_status(self):
        self._show_view("Status Monitor", self._build_status_view)

    def _build_status_view(self):
        frame = ctk.CTkFrame(self.main_content, fg_color="#1E293B", corner_radius=8)
        frame.pack(fill="both", expand=True, padx=10, pady=10)
        ctk.CTkLabel(frame, text="🔧 Service Status Monitor", font=("Arial", 18, "bold")).pack(pady=15)

        # Create new status labels for status monitor page
        self.status_page_agent_label = ctk.CTkLabel(frame, text="Agent: Checking...", font=("Consolas", 14))
        self.status_page_agent_label.pack(pady=10)
        
        self.status_page_tsp_label = ctk.CTkLabel(frame, text="TSP: Checking...", font=("Consolas", 14))
        self.status_page_tsp_label.pack(pady=10)
        
        self.status_page_benchmark_label = ctk.CTkLabel(frame, text="Benchmark: Checking...", font=("Consolas", 14))
        self.status_page_benchmark_label.pack(pady=10)
        
        # Add refresh button
        ctk.CTkButton(frame, text="🔄 Refresh Status", command=self._check_services_for_status_page,
                     fg_color="#3B82F6", hover_color="#2563EB", width=120).pack(pady=20)
        
        self._check_services_for_status_page()

    def _check_services_for_status_page(self):
        """Check service status specifically for status monitor page"""
        def check():
            agent_ok, agent_status = self.agent_client.check_health()
            tsp_ok, tsp_status = self.agent_client.check_tsp_ping()
            benchmark_ok, benchmark_status = self.agent_client.check_benchmark_ping()
            self.root.after(0, lambda: self._update_status_page_ui(agent_ok, agent_status, tsp_ok, tsp_status, benchmark_ok, benchmark_status))
        threading.Thread(target=check, daemon=True).start()

    def _update_status_page_ui(self, agent_ok: bool, agent_status: str, tsp_ok: bool, tsp_status: str, benchmark_ok: bool = False, benchmark_status: str = "offline"):
        """Update UI for status monitor page"""
        if hasattr(self, 'status_page_agent_label'):
            agent_text = "Online ✅" if agent_ok else ("Busy ⏳" if agent_status == "timeout" else "Offline ❌")
            agent_color = "#22C55E" if agent_ok else ("#EAB308" if agent_status == "timeout" else "#EF4444")
            self.status_page_agent_label.configure(text=f"Agent: {agent_text}", text_color=agent_color)
        if hasattr(self, 'status_page_tsp_label'):
            tsp_text = "Online ✅" if tsp_ok else ("Busy ⏳" if tsp_status == "timeout" else "Offline ❌")
            tsp_color = "#22C55E" if tsp_ok else ("#EAB308" if tsp_status == "timeout" else "#EF4444")
            self.status_page_tsp_label.configure(text=f"TSP: {tsp_text}", text_color=tsp_color)
        if hasattr(self, 'status_page_benchmark_label'):
            benchmark_text = "Online ✅" if benchmark_ok else ("Busy ⏳" if benchmark_status == "timeout" else "Offline ❌")
            benchmark_color = "#22C55E" if benchmark_ok else ("#EAB308" if benchmark_status == "timeout" else "#EF4444")
            self.status_page_benchmark_label.configure(text=f"Benchmark: {benchmark_text}", text_color=benchmark_color)
        self._update_status_ui(agent_ok, agent_status, tsp_ok, tsp_status, benchmark_ok, benchmark_status)

    def _show_config(self):
        self._show_view("Algorithm Config", self._build_config_view)

    def _build_config_view(self):
        frame = ctk.CTkFrame(self.main_content, fg_color="#1E293B", corner_radius=8)
        frame.pack(fill="both", expand=True, padx=10, pady=10)
        ctk.CTkLabel(frame, text="⚙️ Algorithm Parameter Configuration", font=("Arial", 18, "bold")).pack(pady=10)

        notebook = ctk.CTkTabview(frame)
        notebook.pack(fill="both", expand=True, padx=10, pady=10)

        tab_ga = notebook.add("Genetic Algorithm")
        tab_sa = notebook.add("Simulated Annealing")
        tab_aco = notebook.add("Ant Colony Optimization")

        self._build_ga_config(tab_ga)
        self._build_sa_config(tab_sa)
        self._build_aco_config(tab_aco)

        btn_frame = ctk.CTkFrame(frame, fg_color="transparent")
        btn_frame.pack(pady=10)
        ctk.CTkButton(btn_frame, text="💾 Save Config", command=self._save_all_config,
                     fg_color="#10B981", hover_color="#059669", width=120).pack(side="left", padx=5)
        ctk.CTkButton(btn_frame, text="🔄 Reset Default", command=self._reset_all_config,
                     fg_color="#6B7280", hover_color="#4B5563", width=120).pack(side="left", padx=5)

    def _build_ga_config(self, parent):
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.pack(fill="x", padx=20, pady=10)
        self.ga_params = {}
        for i, (key, (label, default)) in enumerate(self.DEFAULT_GA_PARAMS.items()):
            row, col = i // 3, (i % 3) * 2
            ctk.CTkLabel(frame, text=f"{label}:", font=("Arial", 11)).grid(row=row, column=col, sticky="w", padx=5, pady=3)
            entry = ctk.CTkEntry(frame, width=100)
            entry.insert(0, default)
            entry.grid(row=row, column=col + 1, sticky="w", padx=5, pady=3)
            self.ga_params[key] = entry

    def _build_sa_config(self, parent):
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.pack(fill="x", padx=20, pady=10)
        self.sa_params = {}
        for i, (key, (label, default)) in enumerate(self.DEFAULT_SA_PARAMS.items()):
            row, col = i // 3, (i % 3) * 2
            ctk.CTkLabel(frame, text=f"{label}:", font=("Arial", 11)).grid(row=row, column=col, sticky="w", padx=5, pady=3)
            entry = ctk.CTkEntry(frame, width=100)
            entry.insert(0, default)
            entry.grid(row=row, column=col + 1, sticky="w", padx=5, pady=3)
            self.sa_params[key] = entry

    def _build_aco_config(self, parent):
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.pack(fill="x", padx=20, pady=10)
        self.aco_params = {}
        for i, (key, (label, default)) in enumerate(self.DEFAULT_ACO_PARAMS.items()):
            row, col = i // 3, (i % 3) * 2
            ctk.CTkLabel(frame, text=f"{label}:", font=("Arial", 11)).grid(row=row, column=col, sticky="w", padx=5, pady=3)
            entry = ctk.CTkEntry(frame, width=100)
            entry.insert(0, default)
            entry.grid(row=row, column=col + 1, sticky="w", padx=5, pady=3)
            self.aco_params[key] = entry

    def _parse_param_value(self, value: str) -> float:
        """Parse parameter value, supports int and float"""
        try:
            return float(value) if "." in value else int(value)
        except ValueError:
            return 0.0

    def _save_all_config(self):
        try:
            ga_cfg = {k: self._parse_param_value(v.get()) for k, v in self.ga_params.items()}
            sa_cfg = {k: self._parse_param_value(v.get()) for k, v in self.sa_params.items()}
            aco_cfg = {k: self._parse_param_value(v.get()) for k, v in self.aco_params.items()}

            payload = {
                "ga_params": ga_cfg,
                "sa_params": sa_cfg,
                "aco_params": aco_cfg
            }

            resp = requests.post("http://localhost:5001/api/tsp/config", json=payload, timeout=10)
            if resp.status_code == 200:
                self._insert_message("[System] ✅ Algorithm parameters saved", self.AGENT_COLOR)
            else:
                self._insert_message(f"[System] ❌ Save failed: {resp.text}", self.ERROR_COLOR)
        except Exception as e:
            self._insert_message(f"[System] ❌ Save failed: {str(e)}", self.ERROR_COLOR)

    def _reset_all_config(self):
        for key, entry in self.ga_params.items():
            entry.delete(0, "end")
            entry.insert(0, self.DEFAULT_GA_PARAMS[key][1])
        for key, entry in self.sa_params.items():
            entry.delete(0, "end")
            entry.insert(0, self.DEFAULT_SA_PARAMS[key][1])
        for key, entry in self.aco_params.items():
            entry.delete(0, "end")
            entry.insert(0, self.DEFAULT_ACO_PARAMS[key][1])
        self._insert_message("[System] ✅ Config reset to default", self.AGENT_COLOR)

    def _format_benchmark_ui(self, result: dict) -> str:
        lines = ["=" * 60, "📊 Benchmark Result", "=" * 60,
                f"\n🎯 Test Config:\n   Node Count: {result.get('test_case', {}).get('num_nodes', 'N/A')}\n   Runs: {result.get('num_runs', 1)}",
                f"\n📈 Algorithm Ranking:\n" + "-" * 60]
        medals = ["🥇", "🥈", "🥉", "  "]
        comparison = result.get("comparison", {})
        for rank, algo in enumerate(comparison.get("ranked_algorithms", []), 1):
            algo_data = comparison.get("comparison", {}).get(algo, {})
            if not algo_data:
                continue
            medal = medals[rank - 1] if rank <= 3 else "  "
            lines.extend([f"\n{medal} {rank}. {algo_data.get('algorithm', algo)}",
                         f"   Distance: {algo_data.get('mean_distance', 0):.2f}m",
                         f"   Time: {algo_data.get('mean_time', 0) * 1000:.2f}ms",
                         f"   Stability: {algo_data.get('stability_score', 0):.2%}"])
        best = result.get("best", {})
        lines.extend(["\n" + "=" * 60, f"🏆 Best Algorithm: {best.get('algorithm', 'N/A')}",
                     f"   Best Distance: {best.get('total_distance', 0):.2f}m", "=" * 60])
        return "\n".join(lines)


if __name__ == "__main__":
    root = ctk.CTk()
    app = LogisticsUI(root)
    root.mainloop()
