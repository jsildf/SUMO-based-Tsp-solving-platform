from flask import Flask, request, jsonify
import requests
import zmq
import logging
import re
import json
import time
from datetime import datetime
from typing import Dict, List, Optional
import sys
import os

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, "src", "config"))

from src.config.config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL, AGENT_CONFIG, ZHITU_API_KEY, ZHITU_BASE_URL, ZHITU_MODEL, LLM_PROVIDER

# Configure logging - Output to both console and file
log_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

# Console handler
console_handler = logging.StreamHandler()
console_handler.setFormatter(log_formatter)

# File handler
file_handler = logging.FileHandler('agent_service.log', encoding='utf-8')
file_handler.setFormatter(log_formatter)

# Configure root logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.addHandler(console_handler)
logger.addHandler(file_handler)

# Disable Flask default logging
logging.getLogger('werkzeug').setLevel(logging.WARNING)

app = Flask(__name__)

CONFIG = {
    "agent_port": 5000,
    "tsp_service_url": "http://localhost:5001/api/tsp/solve",
    "tsp_generate_tasks_url": "http://localhost:5001/api/tsp/generate_tasks",
    "benchmark_url": "http://localhost:5002/api/benchmark/run",
    "zmq_port": 5555,
    "depot_id": "candidate_357",
    "max_tasks": 100,
    "min_tasks": 1,
    "default_tasks": 20
}

TASK_KEYWORDS = [
    "plan", "route", "delivery", "task", "schedule", "path", "optimal", "plan route",
    "delivery point", "task point", "package", "ship", "logistics", "transport", "scheduling",
    "help me", "arrange", "optimize", "calculate", "solve",
    "规划", "路线", "配送", "任务", "调度", "路径", "最优", "规划路线",
    "配送点", "任务点", "包裹", "送货", "物流", "运输", "调度方案",
    "帮我", "安排", "优化", "计算", "求解"
]

BENCHMARK_KEYWORDS = [
    "benchmark", "performance test", "algorithm evaluation", "comparison", "benchmarking",
    "compare", "algorithm compare", "multi-algorithm", "four algorithms",
    "test algorithm", "algorithm performance", "evaluate algorithm",
    "基准测试", "性能测试", "算法评估", "对比测试", "跑分",
    "性能对比", "算法对比", "多算法", "四种算法",
    "测试算法", "算法性能", "评估算法"
]


class ZhipuClient:
    """Zhipu AI (GLM) API Client"""

    def __init__(self, api_key: str, base_url: str, model: str):
        self.api_key = api_key
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

    def chat(self, messages: List[Dict], temperature: float = 0.7,
             max_tokens: int = 1000) -> Optional[str]:
        """Call Zhipu AI Chat API"""
        url = f"{self.base_url}/chat/completions"

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        }

        try:
            response = requests.post(
                url,
                headers=self.headers,
                json=payload,
                timeout=AGENT_CONFIG.get("llm_timeout", 60)
            )

            if response.status_code == 200:
                result = response.json()
                return result["choices"][0]["message"]["content"]
            else:
                logger.error(f"Zhipu AI API error: {response.status_code} - {response.text}")
                return None

        except requests.exceptions.Timeout:
            logger.error("Zhipu AI API request timed out")
            return None
        except Exception as e:
            logger.error(f"Zhipu AI API call failed: {e}")
            return None

    def test_connection(self) -> bool:
        """Test API connection"""
        messages = [{"role": "user", "content": "Hello"}]
        result = self.chat(messages, max_tokens=10)
        return result is not None


class MessageClassifier:
    """Message Classifier - Distinguish task commands from general chat"""
    
    CLASSIFICATION_PROMPT = """You are a message classifier. Please determine if the user's message is related to "logistics delivery, route planning, task scheduling".

If the message contains the following intents, return "task":
- Plan delivery routes
- Calculate optimal paths
- Arrange delivery tasks
- Logistics scheduling related

Otherwise return "chat".

Return only one word: task or chat, no other content.

User message: {message}"""

    def __init__(self, zhipu_client: ZhipuClient):
        self.client = zhipu_client
        self.use_llm = True

        if not self.client.api_key:
            logger.warning("Zhipu API Key not configured, will use keyword classification mode")
            self.use_llm = False
    
    def classify(self, message: str) -> str:
        """Classify message type - prioritize keywords to avoid LLM calls"""
        message_lower = message.lower()
        
        # 1. First check special keywords
        special_type = self._check_special_keywords(message)
        if special_type:
            return special_type
        
        # 2. Use keyword classification (avoid LLM)
        keyword_result = self._classify_with_keywords(message)
        if keyword_result != "chat":
            return keyword_result
        
        # 3. Use LLM only when keywords cannot determine
        if self.use_llm:
            return self._classify_with_llm(message)
        
        return "chat"
    
    def _check_special_keywords(self, message: str) -> str:
        """Check special keywords, priority match"""
        message_lower = message.lower()
        
        identity_keywords = ["who are you", "what can you do", "features", "introduce yourself", "what is your purpose", "help", "你是谁", "你能做什么", "有什么功能", "介绍一下", "你是干什么的", "帮助"]
        for keyword in identity_keywords:
            if keyword in message_lower:
                return "identity"
        
        analysis_keywords = ["analyze results", "view results", "performance analysis", "evaluate results", "结果分析", "查看结果", "分析结果", "性能分析", "评估结果", "查看分析"]
        for keyword in analysis_keywords:
            if keyword in message_lower:
                return "analysis"
        
        compare_keywords = ["compare algorithms", "algorithm comparison", "compare two algorithms", "对比算法", "算法对比", "比较算法", "对比两种算法", "算法比较"]
        for keyword in compare_keywords:
            if keyword in message_lower:
                return "compare"

        for keyword in BENCHMARK_KEYWORDS:
            if keyword in message_lower:
                return "benchmark"

        return None
    
    def _classify_with_llm(self, message: str) -> str:
        """Classify with LLM"""
        prompt = self.CLASSIFICATION_PROMPT.format(message=message)
        messages = [{"role": "user", "content": prompt}]
        
        result = self.client.chat(messages, temperature=0.1, max_tokens=10)
        
        if result:
            result = result.strip().lower()
            if result in ["task", "chat"]:
                return result
        
        return self._classify_with_keywords(message)
    
    def _classify_with_keywords(self, message: str) -> str:
        """Classify with keywords"""
        message_lower = message.lower()
        
        num_match = re.search(r'(\d+)\s*(tasks?|points?|packages?|delivery points?)|(\d+)\s*个?(任务|点|包裹|配送点)', message)
        if num_match:
            return "task"
        
        for keyword in TASK_KEYWORDS:
            if keyword in message_lower:
                return "task"
        
        return "chat"


class TaskParser:
    """Task Command Parser"""
    
    PARSER_PROMPT = """You are an intelligent assistant for a logistics scheduling system. Your task is to parse the user's natural language commands and extract key information.

Please return JSON format parsing results based on user instructions, including the following fields:
- num_tasks: Number of tasks (integer, default 20)
- priority: Priority, optional values: high, medium, low (default medium)
- description: Brief description of user intent

Examples:
User input: "Help me plan the optimal route for 15 delivery points"
Return: {{"num_tasks": 15, "priority": "medium", "description": "Plan optimal route for 15 delivery points"}}

User input: "Plan 20 task points, this is urgent"
Return: {{"num_tasks": 20, "priority": "high", "description": "Urgent delivery task, 20 delivery points"}}

Return only JSON, no other content.

User input: {message}"""

    def __init__(self, zhipu_client: ZhipuClient):
        self.client = zhipu_client
        self.use_llm = True

        if not self.client.api_key:
            logger.warning("Zhipu API Key not configured, will use rule-based parsing mode")
            self.use_llm = False

    def parse(self, message: str) -> Dict:
        """Parse task command"""
        if self.use_llm:
            return self._parse_with_llm(message)
        else:
            return self._parse_with_rules(message)
    
    def _parse_with_llm(self, message: str) -> Dict:
        """Parse with LLM"""
        prompt = self.PARSER_PROMPT.format(message=message)
        messages = [{"role": "user", "content": prompt}]
        
        response = self.client.chat(messages, temperature=0.3, max_tokens=200)
        
        if response:
            try:
                cleaned = response.strip()
                if cleaned.startswith("```"):
                    cleaned = re.sub(r'^```(?:json)?\s*', '', cleaned)
                    cleaned = re.sub(r'\s*```$', '', cleaned)
                
                logger.info(f"LLM response: {cleaned}")
                result = json.loads(cleaned)
                
                if "num_tasks" not in result:
                    result["num_tasks"] = CONFIG["default_tasks"]
                
                num_tasks = result.get("num_tasks")
                if isinstance(num_tasks, str):
                    match = re.search(r'\d+', num_tasks)
                    num_tasks = int(match.group()) if match else CONFIG["default_tasks"]
                elif num_tasks is None:
                    num_tasks = CONFIG["default_tasks"]
                else:
                    num_tasks = int(num_tasks)
                
                result["num_tasks"] = max(CONFIG["min_tasks"], 
                                         min(num_tasks, CONFIG["max_tasks"]))
                
                if "priority" not in result:
                    result["priority"] = "medium"
                if "description" not in result:
                    result["description"] = message
                
                return result
            except Exception as e:
                logger.warning(f"LLM parsing failed: {response}, error: {e}")
        
        return self._parse_with_rules(message)
    
    def _parse_with_rules(self, message: str) -> Dict:
        """Rule-based parsing"""
        num_match = re.search(r'(\d+)\s*(tasks?|points?|packages?)|(\d+)\s*个?(任务|点|包裹|配送点)', message)
        num_tasks = int(num_match.group(1) or num_match.group(3)) if num_match else CONFIG["default_tasks"]
        
        priority = "medium"
        if "urgent" in message.lower() or "紧急" in message:
            priority = "high"
        
        return {
            "num_tasks": max(CONFIG["min_tasks"], min(num_tasks, CONFIG["max_tasks"])),
            "priority": priority,
            "description": message
        }


class ChatResponder:
    """Chat Responder"""
    
    SYSTEM_PROMPT = """You are "Xiao Gang", an intelligent assistant for a Hong Kong logistics scheduling system. Your responsibilities are:

1. Help users plan delivery routes in Hong Kong
2. Answer questions about Hong Kong logistics delivery
3. Provide system usage help

Background information:
- Delivery area covers all districts of Hong Kong (Hong Kong Island, Kowloon, New Territories, Outlying Islands)
- System uses genetic algorithms to optimize delivery routes
- Supports English and Chinese communication

Please respond to users in a friendly, professional style in English. Keep responses concise and friendly."""

    def __init__(self, zhipu_client: ZhipuClient):
        self.client = zhipu_client
        self.conversation_history: List[Dict] = []

    def respond(self, message: str) -> str:
        """Generate chat response - prioritize fallback responses to avoid LLM calls"""
        # 1. First use fallback response (fast)
        fallback = self._fallback_response(message)
        if fallback and not fallback.startswith("I understand"):
            return fallback
        
        # 2. If no API Key, use fallback response
        if not self.client.api_key:
            return fallback
        
        # 3. Try LLM (may timeout)
        try:
            messages = [{"role": "system", "content": self.SYSTEM_PROMPT}]
            messages.extend(self.conversation_history[-6:])
            messages.append({"role": "user", "content": message})
            
            response = self.client.chat(messages, temperature=0.7, max_tokens=500)
            
            if response:
                self.conversation_history.append({"role": "user", "content": message})
                self.conversation_history.append({"role": "assistant", "content": response})
                return response
        except Exception as e:
            logger.warning(f"LLM response failed, using fallback response: {e}")
        
        return fallback
    
    def _fallback_response(self, message: str) -> str:
        """Fallback response"""
        fallback_responses = {
            "hello": "Hello! I'm Xiao Gang, your Hong Kong logistics assistant. How can I help you?",
            "help": "I can help you:\n1. Plan Hong Kong delivery routes (e.g., 'Plan a route for 15 delivery points')\n2. Answer Hong Kong logistics questions\n3. Provide system usage help",
            "thanks": "You're welcome! Let me know anytime you need help!",
            "hong kong": "I'm a logistics assistant dedicated to serving the Hong Kong region, covering Hong Kong Island, Kowloon, New Territories, and Outlying Islands."
        }
        
        for key, response in fallback_responses.items():
            if key.lower() in message.lower():
                return response
        
        return "I understand your question. To plan Hong Kong delivery routes, please tell me the number of delivery points, e.g., 'Help me plan the optimal route for 15 delivery points'."


class AgentCore:
    """Agent Core Processor"""

    def __init__(self):
        if LLM_PROVIDER == "zhitu":
            self.llm_client = ZhipuClient(
                api_key=ZHITU_API_KEY,
                base_url=ZHITU_BASE_URL,
                model=ZHITU_MODEL
            )
            self.llm_name = "Zhipu AI"
        else:
            self.llm_client = DeepSeekClient(
                api_key=DEEPSEEK_API_KEY,
                base_url=DEEPSEEK_BASE_URL,
                model=DEEPSEEK_MODEL
            )
            self.llm_name = "DeepSeek"

        self.classifier = MessageClassifier(self.llm_client)
        self.task_parser = TaskParser(self.llm_client)
        self.chat_responder = ChatResponder(self.llm_client)

        self.system_state = {
            "status": "ready",
            "last_command": None,
            "current_route": None,
            "total_distance": None,
            "timestamp": datetime.now().isoformat()
        }
        
        # Statistics
        self.request_count = 0
        self.error_count = 0

        if self.llm_client.test_connection():
            logger.info(f"{self.llm_name} API connected successfully")
        else:
            logger.warning(f"{self.llm_name} API connection failed, will use fallback mode")
    
    def process_message(self, message: str) -> Dict:
        """Process user messages - unified entry point"""
        self.request_count += 1
        logger.info(f"[{self.request_count}] Processing message: {message}")
        self.system_state["last_command"] = message
        
        try:
            message_type = self.classifier.classify(message)
            logger.info(f"Message classified as: {message_type}")
            
            if message_type == "identity":
                return self._handle_identity()
            elif message_type == "analysis":
                return self._handle_analysis()
            elif message_type == "compare":
                return self._handle_algorithm_compare()
            elif message_type == "benchmark":
                return self._handle_benchmark(message)
            elif message_type == "task":
                return self._handle_task(message)
            else:
                return self._handle_chat(message)
        except Exception as e:
            self.error_count += 1
            logger.error(f"Message processing exception: {e}", exc_info=True)
            return {
                "success": False,
                "type": "error",
                "message": f"Processing failed: {str(e)}"
            }
    
    def _handle_identity(self) -> Dict:
        """Handle identity Q&A"""
        response_text = """🤖 I'm "Xiao Gang", the intelligent assistant for the Hong Kong Logistics Scheduling System

I can provide you with the following services:

🚚 Route Planning Service
   • Plan optimal routes based on number of delivery points
   • Support congestion-avoiding path planning
   • Automatically calculate total distance and delivery time

🔄 TSP Algorithm Support
   • Genetic Algorithm: Suitable for large-scale delivery point planning (>20 points)
   • Nearest Neighbor Algorithm: Suitable for small-scale quick planning (≤20 points)
   • Automatically select optimal algorithm

🗺️ SUMO Simulation Integration
   • Highlight delivery routes on map
   • Real-time simulation of delivery process
   • Visualize road network

📊 Result Analysis
   • Path length evaluation
   • Algorithm performance analysis
   • Optimization suggestions

💬 Interaction Mode
   • Support natural language interaction
   • Intelligently understand delivery needs
   • Provide personalized suggestions

━━━━━━━━━━━━━━━━━━━━━━━━━━
💡 Quick Start:
   • "Plan 10 delivery points"
   • "Plan 20 congestion-avoiding routes"
   • "View planning result analysis"
━━━━━━━━━━━━━━━━━━━━━━━━━━"""
        
        return {
            "success": True,
            "type": "identity",
            "message": response_text,
            "data": {}
        }
    
    def _handle_analysis(self) -> Dict:
        """Handle result analysis request"""
        logger.info(f"Analysis request - current state: {self.system_state}")
        
        if not self.system_state.get("current_route"):
            logger.warning("No planning result available")
            return {
                "success": False,
                "type": "analysis",
                "message": "❌ No planning result available, please perform path planning first.\n\n💡 Say 'Help me plan 10 delivery points' to start planning.",
                "data": {}
            }
        
        total_distance = self.system_state.get("total_distance", 0)
        route = self.system_state.get("current_route", [])
        num_points = len(route) - 2 if route else 0
        
        logger.info(f"Analysis data: total distance={total_distance}, delivery points={num_points}")
        
        avg_distance = total_distance / num_points if num_points > 0 else 0
        
        if total_distance < 1000:
            distance_level = "Excellent"
            distance_emoji = "✅"
        elif total_distance < 3000:
            distance_level = "Good"
            distance_emoji = "⚠️"
        else:
            distance_level = "Long"
            distance_emoji = "❌"
        
        if avg_distance < 200:
            avg_level = "Excellent"
            avg_emoji = "✅"
        elif avg_distance < 500:
            avg_level = "Good"
            avg_emoji = "⚠️"
        else:
            avg_level = "Long"
            avg_emoji = "❌"
        
        coverage = (num_points / 500) * 100 if num_points > 0 else 0
        
        response_text = f"""
╔══════════════════════════════════════════╗
║        📊 Route Planning Result Analysis                ║
╠══════════════════════════════════════════╣
║  📈 Efficiency Evaluation                             ║
║  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ║
║  • Total path length: {total_distance:.2f} meters              ║
║    Evaluation: {distance_emoji} {distance_level}                          ║
║  • Average delivery distance: {avg_distance:.2f} meters/point          ║
║    Evaluation: {avg_emoji} {avg_level}                          ║
╠══════════════════════════════════════════╣
║  🎯 Coverage Analysis                             ║
║  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ║
║  • Number of delivery points: {num_points}                    ║
║  • Network coverage: {coverage:.1f}%                   ║
║  • Number of path nodes: {len(route)}                     ║
╠══════════════════════════════════════════╣
║  💡 Optimization Suggestions                             ║
║  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ║"""
        
        suggestions = []
        if total_distance > 3000:
            suggestions.append("  • Consider reducing the number of delivery points or分批配送")
        if avg_distance > 500:
            suggestions.append("  • Distribution points are scattered, suggest optimizing location selection")
        if num_points > 30:
            suggestions.append("  • Large-scale distribution recommends using genetic algorithm")
        if num_points < 10:
            suggestions.append("  • Small-scale distribution can use nearest neighbor algorithm for quick solution")
        
        if not suggestions:
            suggestions.append("  • Current planning result is good, no optimization needed")
        
        response_text += "\n" + "\n".join(suggestions)
        response_text += "\n╚══════════════════════════════════════════╝"
        
        logger.info("Analysis completed")
        
        return {
            "success": True,
            "type": "analysis",
            "message": response_text,
            "data": {
                "total_distance": total_distance,
                "num_points": num_points,
                "avg_distance": avg_distance,
                "distance_level": distance_level,
                "avg_level": avg_level
            }
        }
    
    def _handle_algorithm_compare(self) -> Dict:
        """Handle algorithm comparison request - actually run two algorithms and compare"""
        logger.info("Starting algorithm comparison...")
        
        if not self.system_state.get("last_task_indices"):
            return {
                "success": False,
                "type": "compare",
                "message": "❌ No task data available, please perform path planning first.\n\n💡 Say 'Help me plan 10 delivery points' to start planning.",
                "data": {}
            }
        
        task_indices = self.system_state.get("last_task_indices", [])
        if not task_indices:
            return {
                "success": False,
                "type": "compare",
                "message": "❌ Task data lost, please replan the path.",
                "data": {}
            }
        
        try:
            nn_result = self._call_tsp_with_algorithm(task_indices, "nearest_neighbor")
            ga_result = self._call_tsp_with_algorithm(task_indices, "genetic")
            
            if not nn_result.get("success") or not ga_result.get("success"):
                return {
                    "success": False,
                    "type": "compare",
                    "message": "❌ Algorithm comparison failed, please check TSP service.",
                    "data": {}
                }
            
            nn_distance = nn_result.get("total_distance", 0)
            ga_distance = ga_result.get("total_distance", 0)
            nn_time = nn_result.get("compute_time", 0)
            ga_time = ga_result.get("compute_time", 0)
            
            if ga_distance > 0:
                improvement = (nn_distance - ga_distance) / ga_distance * 100
            else:
                improvement = 0
            
            if ga_distance < nn_distance:
                winner = "Genetic Algorithm"
                winner_emoji = "🏆"
            elif nn_distance < ga_distance:
                winner = "Nearest Neighbor"
                winner_emoji = "🏆"
            else:
                winner = "Tie"
                winner_emoji = "🤝"
            
            response_text = f"""
╔══════════════════════════════════════════════════════╗
║            📊 Algorithm Comparison Analysis Report                        ║
╠══════════════════════════════════════════════════════╣
║  📋 Test Conditions                                         ║
║  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ║
║  • Number of delivery points: {len(task_indices)}                            ║
║  • Test time: {datetime.now().strftime('%H:%M:%S')}                              ║
╠══════════════════════════════════════════════════════╣
║  🔬 Nearest Neighbor (Nearest Neighbor + 2-opt)            ║
║  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ║
║  • Path length: {nn_distance:.2f} meters                            ║
║  • Computation time: {nn_time:.4f} seconds                              ║
║  • Algorithm feature: Fast, local optimum                            ║
╠══════════════════════════════════════════════════════╣
║  🧬 Genetic Algorithm (Genetic Algorithm)                      ║
║  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ║
║  • Path length: {ga_distance:.2f} meters                            ║
║  • Computation time: {ga_time:.4f} seconds                              ║
║  • Algorithm feature: Global search, iterative optimization                        ║
╠══════════════════════════════════════════════════════╣
║  📈 Comparison Results                                         ║
║  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ║
║  • Path difference: {abs(nn_distance - ga_distance):.2f} meters                        ║
║  • Optimization degree: {abs(improvement):.1f}%                             ║
║  • Time difference: {abs(nn_time - ga_time):.4f} seconds                        ║
║  • {winner_emoji} Recommended algorithm: {winner}                              ║
╠══════════════════════════════════════════════════════╣
║  💡 Analysis Suggestions                                         ║
║  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ║"""
            
            suggestions = []
            if nn_time < ga_time and nn_distance <= ga_distance * 1.1:
                suggestions.append("  • Small-scale distribution recommends using nearest neighbor (fast and efficient)")
            if ga_distance < nn_distance * 0.95:
                suggestions.append("  • Pursuing optimal path recommends using genetic algorithm")
            if len(task_indices) > 20:
                suggestions.append("  • Large-scale distribution recommends using genetic algorithm for better results")
            if len(task_indices) <= 10:
                suggestions.append("  • Small-scale distribution has little difference between algorithms, prefer faster one")
            
            if not suggestions:
                suggestions.append("  • Choose appropriate algorithm based on actual needs")
            
            response_text += "\n" + "\n".join(suggestions)
            response_text += "\n╚══════════════════════════════════════════════════════╝"
            
            logger.info(f"Algorithm comparison completed: NN={nn_distance:.2f}m, GA={ga_distance:.2f}m")
            
            return {
                "success": True,
                "type": "compare",
                "message": response_text,
                "data": {
                    "nn_distance": nn_distance,
                    "ga_distance": ga_distance,
                    "nn_time": nn_time,
                    "ga_time": ga_time,
                    "improvement": improvement,
                    "winner": winner,
                    "task_count": len(task_indices)
                }
            }
            
        except Exception as e:
            logger.error(f"Algorithm comparison failed: {e}", exc_info=True)
            return {
                "success": False,
                "type": "compare",
                "message": f"❌ Algorithm comparison failed: {str(e)}",
                "data": {}
            }

    def _handle_benchmark(self, message: str) -> Dict:
        """Handle benchmark test request"""
        try:
            import re

            num_match = re.search(r'(\d+)\s*个?', message)
            num_nodes = int(num_match.group(1)) if num_match else 20

            num_nodes = max(5, min(num_nodes, 50))

            algorithms = ["nn", "ga", "sa", "aco"]
            if "nn" in message.lower() or "最近邻" in message or "nearest" in message.lower():
                algorithms = ["nn"]
            elif "遗传" in message or "genetic" in message.lower():
                algorithms = ["ga"]
            elif "退火" in message or "annealing" in message.lower():
                algorithms = ["sa"]
            elif "蚁群" in message or "ant" in message.lower():
                algorithms = ["aco"]

            num_runs = 1
            if "多次" in message or "几轮" in message or "multiple" in message.lower():
                num_runs = 3

            payload = {
                "num_nodes": num_nodes,
                "algorithms": algorithms,
                "num_runs": num_runs
            }

            logger.info(f"Initiating benchmark test: num_nodes={num_nodes}, algorithms={algorithms}")

            try:
                response = requests.post(
                    CONFIG["benchmark_url"],
                    json=payload,
                    timeout=120
                )

                if response.status_code == 200:
                    result = response.json()

                    if result.get("success"):
                        comparison = result.get("comparison", {})
                        routes = result.get("routes", [])

                        comparison_text = self._format_benchmark_result(result)

                        return {
                            "success": True,
                            "type": "benchmark",
                            "message": comparison_text,
                            "data": {
                                "num_nodes": num_nodes,
                                "algorithms": algorithms,
                                "comparison": comparison,
                                "routes": routes,
                                "best": result.get("best", {})
                            }
                        }
                else:
                    return {
                        "success": False,
                        "type": "benchmark",
                        "message": f"Benchmark test service is temporarily unavailable, please try again later.",
                        "data": {}
                    }

            except requests.exceptions.ConnectionError:
                return {
                    "success": False,
                    "type": "benchmark",
                    "message": "Cannot connect to benchmark service (port 5002), please ensure the service is started.",
                    "data": {}
                }

        except Exception as e:
            logger.error(f"Benchmark test failed: {e}", exc_info=True)
            return {
                "success": False,
                "type": "benchmark",
                "message": f"Benchmark test failed: {str(e)}",
                "data": {}
            }

    def _format_benchmark_result(self, result: Dict) -> str:
        """Format benchmark test result"""
        comparison = result.get("comparison", {})
        best_algo = result.get("best", {})

        lines = []
        lines.append("\n" + "=" * 70)
        lines.append("📊 Benchmark Test Result".center(70))
        lines.append("=" * 70)

        lines.append(f"\n🎯 Test Configuration:")
        lines.append(f"   • Number of nodes: {result.get('test_case', {}).get('num_nodes', 'N/A')}")
        lines.append(f"   • Number of runs: {result.get('num_runs', 1)}")

        lines.append(f"\n📈 Algorithm Ranking:")
        lines.append("-" * 70)

        ranked = comparison.get("ranked_algorithms", [])

        for rank, algo in enumerate(ranked, 1):
            algo_data = comparison.get("comparison", {}).get(algo, {})
            if not algo_data:
                continue

            emoji = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else "  "

            lines.append(f"{emoji} {rank}. {algo_data.get('algorithm', algo)}")
            lines.append(f"      Distance: {algo_data.get('mean_distance', 0):.2f}m")
            lines.append(f"      Time: {algo_data.get('mean_time', 0)*1000:.2f}ms")
            lines.append(f"      Stability: {algo_data.get('stability_score', 0):.2%}")

            gap = algo_data.get("gap_to_best", 0)
            if gap and gap > 0:
                lines.append(f"      Gap to best: {gap:.2f}%")
            lines.append("")

        lines.append("-" * 70)
        lines.append(f"🏆 Recommended algorithm: {best_algo.get('algorithm', 'N/A')}")
        lines.append(f"   Best distance: {best_algo.get('total_distance', 0):.2f}m")
        lines.append("=" * 70)

        return "\n".join(lines)

    def _call_tsp_with_algorithm(self, task_indices: list, algorithm: str) -> Dict:
        """Call TSP service with specified algorithm"""
        try:
            payload = {
                "task_indices": task_indices,
                "algorithm": algorithm
            }
            
            response = requests.post(
                CONFIG["tsp_service_url"],
                json=payload,
                timeout=60
            )
            
            if response.status_code == 200:
                return response.json()
            else:
                return {"success": False, "message": f"TSP service error: {response.status_code}"}
                
        except Exception as e:
            logger.error(f"Failed to call TSP service: {e}")
            return {"success": False, "message": str(e)}
    
    def _handle_task(self, message: str) -> Dict:
        """Handle task command"""
        try:
            parsed = self.task_parser.parse(message)
            logger.info(f"Parse result: {parsed}")
            num_tasks = parsed.get("num_tasks", CONFIG["default_tasks"])
            priority = parsed.get("priority", "medium")

            tasks = self._generate_tasks(num_tasks)
            if not tasks:
                return {
                    "success": False,
                    "type": "task",
                    "message": "Cannot generate task points, please check if TSP service is running"
                }

            tsp_result = self._call_tsp_compare(tasks["task_node_ids"], algorithm="all")

            if not tsp_result.get("success", False):
                return {
                    "success": False,
                    "type": "task",
                    "message": f"TSP solving failed: {tsp_result.get('message', 'Unknown error')}"
                }

            self.system_state["current_route"] = tsp_result.get("best", {}).get("order", [])
            self.system_state["total_distance"] = tsp_result.get("best", {}).get("total_distance", 0)
            self.system_state["last_task_node_ids"] = tasks["task_node_ids"]
            self.system_state["status"] = "completed"

            sumo_result = self._send_to_sumo(tsp_result)

            response_text = self._format_comparison_result(tsp_result, num_tasks, sumo_result)

            return {
                "success": True,
                "type": "task",
                "message": response_text,
                "data": {
                    "num_tasks": num_tasks,
                    "priority": priority,
                    "total_distance": tsp_result.get("best", {}).get("total_distance", 0),
                    "compute_time": tsp_result.get("compute_time"),
                    "order": tsp_result.get("best", {}).get("order", []),
                    "node_ids": tasks["task_node_ids"],
                    "winner": tsp_result.get("winner"),
                    "improvement_percentage": tsp_result.get("improvement_percentage"),
                    "algorithms": tsp_result.get("algorithms"),
                    "best": tsp_result.get("best"),
                    "sumo_highlight": sumo_result.get("success", False),
                    "sumo_result": sumo_result
                }
            }
        except Exception as e:
            logger.error(f"Task processing exception: {e}", exc_info=True)
            return {
                "success": False,
                "type": "task",
                "message": f"Task processing failed: {str(e)}"
            }
    
    def _handle_chat(self, message: str) -> Dict:
        """Handle general chat"""
        response = self.chat_responder.respond(message)
        
        return {
            "success": True,
            "type": "chat",
            "message": response
        }
    
    def _format_task_result(self, result: Dict, num_tasks: int, sumo_result: Dict = None) -> str:
        """Format task result - clear structured display"""
        distance = result.get("total_distance", 0)
        compute_time = result.get("compute_time", 0)
        metrics = result.get("metrics", {})
        improvement = metrics.get("improvement_rate_percent", 0)
        node_ids = result.get("node_ids", [])
        order = result.get("order", [])
        
        edge_count = 0
        if sumo_result and sumo_result.get("success"):
            edge_count = sumo_result.get("route", {}).get("edge_count", 0)
        
        route_preview = []
        if node_ids:
            route_preview.append(f"   📍 Start: {node_ids[0]} (Warehouse)")
            if len(node_ids) > 2:
                for i in range(1, min(4, len(node_ids)-1)):
                    route_preview.append(f"   📦 Delivery point{i}: {node_ids[i]}")
                if len(node_ids) > 5:
                    route_preview.append(f"   ... Total {len(node_ids)-2} delivery points ...")
            route_preview.append(f"   🏁 End: {node_ids[-1]} (Return to warehouse)")
        
        sumo_status = ""
        if sumo_result and sumo_result.get("success"):
            sumo_status = f"""
🗺️ SUMO simulation status:
   • Path is highlighted
   • Number of road edges: {edge_count}
   • Can view in SUMO GUI"""
        
        return f"""
╔══════════════════════════════════════════╗
║        ✅ Path planning completed                    ║
╠══════════════════════════════════════════╣
║  📊 Basic information                             ║
║  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ║
║  • Number of delivery points: {num_tasks}                      ║
║  • Total distance: {distance:.2f} meters                    ║
║  • Computation time: {compute_time:.4f} seconds               ║
║  • Path optimization: {improvement:.1f}%                    ║
╠══════════════════════════════════════════╣
║  🛤️ Route preview                             ║
║  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ║
{chr(10).join(route_preview)}
╠══════════════════════════════════════════╣
║  📈 Performance metrics                             ║
║  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ║
║  • Best distance: {metrics.get('best_distance', distance):.2f} meters               ║
║  • Average distance: {metrics.get('avg_distance', 0):.2f} meters                 ║
║  • Number of iterations: {metrics.get('generations', 100)}                     ║
╚══════════════════════════════════════════╝
{sumo_status}

💡 Tip: Say "View result analysis" for detailed evaluation"""
    
    def _send_to_sumo(self, tsp_result: Dict) -> Dict:
        """Send TSP path to SUMO for highlighting via ZMQ (non-blocking)"""
        try:
            routes = tsp_result.get("routes", [])
            winner = tsp_result.get("winner", "")

            if not routes:
                logger.warning("TSP result missing route data")
                return {"success": False, "message": "Missing route data"}

            sumo_payload = {
                "route_id": f"route_{datetime.now().strftime('%Y%m%d%H%M%S')}",
                "routes": routes,
                "winner": winner
            }

            print("\n=== JSON sent by Agent to SUMO via ZMQ ===")
            print(json.dumps(sumo_payload, indent=2, ensure_ascii=False))
            print("=" * 40)

            # Use non-blocking send to avoid getting stuck
            import threading
            import queue
            
            result_queue = queue.Queue()
            
            def send_with_timeout():
                try:
                    context = zmq.Context()
                    socket = context.socket(zmq.PUSH)
                    socket.setsockopt(zmq.SNDTIMEO, 1000)  # 1 second send timeout
                    socket.setsockopt(zmq.LINGER, 0)  # Don't wait
                    socket.setsockopt(zmq.IMMEDIATE, 1)  # Connect immediately
                    socket.connect(f"tcp://localhost:{CONFIG['zmq_port']}")
                    
                    # Use poll to check if writable
                    poller = zmq.Poller()
                    poller.register(socket, zmq.POLLOUT)
                    
                    # Wait at most 2 seconds
                    if poller.poll(2000):
                        socket.send_json(sumo_payload, zmq.NOBLOCK)
                        result_queue.put({"success": True, "message": "Sent to SUMO"})
                    else:
                        result_queue.put({"success": False, "message": "SUMO not ready"})
                    
                    socket.close()
                    context.term()
                except Exception as e:
                    result_queue.put({"success": False, "message": str(e)})
            
            # Start send thread
            send_thread = threading.Thread(target=send_with_timeout, daemon=True)
            send_thread.start()
            send_thread.join(timeout=3)  # Wait at most 3 seconds
            
            if send_thread.is_alive():
                logger.warning("ZMQ send timeout, SUMO may not be started")
                return {"success": False, "message": "SUMO service timeout"}
            
            # Get result
            try:
                result = result_queue.get(timeout=1)
                if result.get("success"):
                    total_nodes = sum(len(r.get("order", [])) for r in routes)
                    total_edges = sum((len(r.get("order", [])) - 1) for r in routes)
                    logger.info(f"SUMO multi-route highlight sent, total {len(routes)} routes")
                    return {
                        "success": True,
                        "message": "Multiple routes sent to SUMO",
                        "routes": {
                            "count": len(routes),
                            "total_edges": total_edges,
                            "total_nodes": total_nodes
                        }
                    }
                else:
                    return result
            except queue.Empty:
                return {"success": False, "message": "Send result timeout"}

        except Exception as e:
            logger.error(f"Failed to send path to SUMO: {e}")
            return {"success": False, "message": str(e)}
    
    def _generate_tasks(self, num_tasks: int) -> Optional[Dict]:
        try:
            response = requests.post(
                CONFIG["tsp_generate_tasks_url"],
                json={"num_tasks": num_tasks},
                timeout=10
            )
            if response.status_code == 200:
                return response.json()
            return None
        except Exception as e:
            logger.error(f"Failed to generate task points: {e}")
            return None
    
    def _call_tsp_compare(self, task_node_ids: List[str], algorithm: str = "all") -> Dict:
        try:
            response = requests.post(
                CONFIG["tsp_service_url"],
                json={"task_node_ids": task_node_ids, "algorithm": algorithm},
                timeout=180
            )
            if response.status_code == 200:
                return response.json()
            return {"success": False, "message": f"TSP service error: {response.status_code}"}
        except Exception as e:
            logger.error(f"Failed to call TSP solver: {e}")
            return {"success": False, "message": str(e)}

    def _format_comparison_result(self, tsp_result: Dict, num_tasks: int, sumo_result: Dict) -> str:
        winner = tsp_result.get("winner", "N/A")
        improvement = tsp_result.get("improvement_percentage", 0)
        best = tsp_result.get("best", {})
        routes = tsp_result.get("routes", [])

        algo_data = {}
        for route in routes:
            algo = route.get("algorithm", "")
            dist = route.get("total_distance", 0)
            t = route.get("compute_time", 0)
            iterations = route.get("iterations", 0)

            if "Nearest Neighbor" in algo:
                algo_data["nn"] = {"dist": dist, "time": t, "algo": "Nearest Neighbor (NN + 2-opt)"}
            elif "Genetic" in algo:
                algo_data["ga"] = {"dist": dist, "time": t, "iter": iterations, "algo": "Genetic Algorithm (GA + 2-opt)"}
            elif "Simulated Annealing" in algo:
                algo_data["sa"] = {"dist": dist, "time": t, "algo": "Simulated Annealing (SA + 2-opt)"}
            elif "Ant Colony" in algo:
                algo_data["aco"] = {"dist": dist, "time": t, "algo": "Ant Colony Optimization (ACO + 2-opt)"}

        route_preview = best.get("order", [])[:6]

        response_text = f"""
╔══════════════════════════════════════════════════════════╗
║        📊 Path planning completed - 4 algorithms comparison                  ║
╠══════════════════════════════════════════════════════════╣
║  📋 Basic information                                           ║
║  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ║
║  • Number of delivery points: {num_tasks}                                      ║
║  • Total distance: {best.get('total_distance', 0):.2f} meters                               ║
║  • Recommended algorithm: {winner}                              ║
╠══════════════════════════════════════════════════════════╣
║  🔬 Algorithm comparison                                           ║
║  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ║"""

        if "nn" in algo_data:
            d = algo_data["nn"]
            response_text += f"""
║  🏃 Nearest Neighbor (NN + 2-opt)                          ║
║     • Path length: {d['dist']:.2f} meters                             ║
║     • Computation time: {d['time']:.4f} seconds                               ║"""

        if "ga" in algo_data:
            d = algo_data["ga"]
            response_text += f"""
║  🧬 Genetic Algorithm (GA + 2-opt)                            ║
║     • Path length: {d['dist']:.2f} meters                             ║
║     • Computation time: {d['time']:.4f} seconds                               ║
║     • Number of iterations: {d['iter']} generations                                  ║"""

        if "sa" in algo_data:
            d = algo_data["sa"]
            response_text += f"""
║  🌡️ Simulated Annealing (SA + 2-opt)                             ║
║     • Path length: {d['dist']:.2f} meters                             ║
║     • Computation time: {d['time']:.4f} seconds                               ║"""

        if "aco" in algo_data:
            d = algo_data["aco"]
            response_text += f"""
║  🐜 Ant Colony Optimization (ACO + 2-opt)                            ║
║     • Path length: {d['dist']:.2f} meters                             ║
║     • Computation time: {d['time']:.4f} seconds                               ║"""

        response_text += f"""
╠══════════════════════════════════════════════════════════╣
║  🛤️ Recommended route                                           ║
║  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  ║
║     📍 Start: {route_preview[0] if len(route_preview) > 0 else 'N/A'}                            ║"""

        for i, node in enumerate(route_preview[1:-1], 1):
            response_text += f"""
║     📦 Delivery point{i}: {node}                      ║"""

        if len(best.get("order", [])) > 6:
            response_text += f"""
║     ... Total {len(best.get('order', []))} nodes                              ║"""

        full_order = best.get("order", [])
        response_text += f"""
║     🏁 End: {full_order[-1] if len(full_order) > 0 else 'N/A'}                             ║
╚══════════════════════════════════════════════════════════╝

🗺️ SUMO simulation status:
    • Path is highlighted
    • Can view in SUMO GUI
"""

        return response_text


agent = AgentCore()


@app.route('/api/agent/message', methods=['POST'])
def handle_message():
    """Unified message processing interface - for UI calling"""
    try:
        data = request.json
        if not data or 'message' not in data:
            return jsonify({"success": False, "message": "Missing message parameter"}), 400
        
        result = agent.process_message(data['message'])
        return jsonify(result)
    except Exception as e:
        logger.error(f"Message processing exception: {e}")
        return jsonify({"success": False, "message": str(e)}), 500


@app.route('/api/agent/command', methods=['POST'])
def handle_command():
    """Compatible with old interface"""
    try:
        data = request.json
        if not data or 'command' not in data:
            return jsonify({"success": False, "message": "Missing command parameter"}), 400
        
        result = agent.process_message(data['command'])
        return jsonify(result)
    except Exception as e:
        logger.error(f"Command processing exception: {e}")
        return jsonify({"success": False, "message": str(e)}), 500


@app.route('/api/agent/status', methods=['GET'])
def get_status():
    return jsonify({
        "success": True,
        "agent_status": agent.system_state,
        "llm_enabled": agent.llm_client.api_key is not None and agent.llm_client.api_key != "your-deepseek-api-key-here",
        "request_count": agent.request_count,
        "error_count": agent.error_count,
        "timestamp": datetime.now().isoformat()
    })


@app.route('/api/agent/health', methods=['GET'])
def health_check():
    return jsonify({
        "status": "healthy",
        "service": "AI Agent for Logistics Scheduling",
        "llm_provider": agent.llm_name,
        "llm_model": agent.llm_client.model,
        "llm_enabled": agent.llm_client.api_key is not None,
        "algorithm": "genetic",
        "timestamp": datetime.now().isoformat()
    })


if __name__ == '__main__':
    logger.info("=" * 60)
    logger.info("AI Agent Logistics Scheduling System")
    logger.info(f"Service running on: http://localhost:{CONFIG['agent_port']}")
    logger.info(f"Depends on TSP service: {CONFIG['tsp_service_url']}")
    logger.info(f"LLM model: {agent.llm_name} - {agent.llm_client.model}")
    logger.info(f"Algorithm: Genetic Algorithm")
    logger.info("=" * 60)
    # Use multi-threaded mode to avoid request blocking
    # Set larger thread pool and request queue
    from werkzeug.serving import ThreadedWSGIServer
    ThreadedWSGIServer.request_queue_size = 128
    app.run(host="0.0.0.0", port=CONFIG["agent_port"], debug=False, threaded=True, processes=1)
