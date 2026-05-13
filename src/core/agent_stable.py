#!/usr/bin/env python
"""
增强版Agent服务 - 带自动恢复和稳定性改进
"""
from flask import Flask, request, jsonify
import requests
import zmq
import logging
import re
import json
import time
import threading
from datetime import datetime
from typing import Dict, List, Optional
import sys
import os

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('agent.log', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, "src", "config"))

from src.config.config import ZHITU_API_KEY, ZHITU_BASE_URL, ZHITU_MODEL, LLM_PROVIDER

app = Flask(__name__)

# Configuration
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

# Service status monitoring
class ServiceMonitor:
    """Service health monitor"""
    def __init__(self):
        self.last_health_check = time.time()
        self.consecutive_failures = 0
        self.max_failures = 3
        self.is_healthy = True
        
    def check_health(self) -> bool:
        """检查服务健康状态"""
        try:
            # Check basic functionality
            if not agent or not agent.llm_client:
                logger.error("Agent或LLM客户端未初始化")
                return False
            
            self.last_health_check = time.time()
            self.consecutive_failures = 0
            self.is_healthy = True
            return True
        except Exception as e:
            self.consecutive_failures += 1
            logger.error(f"健康检查失败 ({self.consecutive_failures}/{self.max_failures}): {e}")
            if self.consecutive_failures >= self.max_failures:
                self.is_healthy = False
            return False

monitor = ServiceMonitor()


class ZhipuClient:
    """智谱 AI (GLM) API客户端 - 带重试机制"""

    def __init__(self, api_key: str, base_url: str, model: str):
        self.api_key = api_key
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        self.session = requests.Session()
        self.session.headers.update(self.headers)

    def chat(self, messages: List[Dict], temperature: float = 0.7,
             max_tokens: int = 1000, retries: int = 3) -> Optional[str]:
        """调用智谱 AI Chat API - 带重试"""
        url = f"{self.base_url}/chat/completions"

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        }

        for attempt in range(retries):
            try:
                response = self.session.post(
                    url,
                    json=payload,
                    timeout=60
                )

                if response.status_code == 200:
                    result = response.json()
                    return result["choices"][0]["message"]["content"]
                elif response.status_code == 429:  # Rate limit
                    wait_time = (attempt + 1) * 2
                    logger.warning(f"Rate limited, waiting {wait_time} seconds before retry")
                    time.sleep(wait_time)
                else:
                    logger.error(f"智谱AI API错误: {response.status_code} - {response.text}")
                    if attempt < retries - 1:
                        time.sleep(1)

            except requests.exceptions.Timeout:
                logger.error(f"智谱AI API请求超时 (尝试 {attempt + 1}/{retries})")
                if attempt < retries - 1:
                    time.sleep(2)
            except Exception as e:
                logger.error(f"智谱AI API调用失败: {e}")
                if attempt < retries - 1:
                    time.sleep(1)

        return None

    def test_connection(self) -> bool:
        """测试API连接"""
        messages = [{"role": "user", "content": "Hello"}]
        result = self.chat(messages, max_tokens=10)
        return result is not None


class MessageClassifier:
    """消息分类器"""
    
    CLASSIFICATION_PROMPT = """你是一个消息分类器。请判断用户的消息是否与"物流配送、路径规划、任务调度"相关。

如果消息包含以下意图，返回 "task"：
- 规划配送路线
- 计算最优路径
- 安排配送任务
- 物流调度相关

否则返回 "chat"。

只返回一个单词：task 或 chat，不要有其他内容。

用户消息：{message}"""

    def __init__(self, zhipu_client: ZhipuClient):
        self.client = zhipu_client
        self.use_llm = True

        if not self.client.api_key:
            logger.warning("智谱API Key未配置，将使用关键词分类模式")
            self.use_llm = False
    
    def classify(self, message: str) -> str:
        """分类消息类型"""
        message_lower = message.lower()
        
        # Check
        if any(kw in message_lower for kw in ["规划", "路线", "配送", "任务", "调度", "路径", "最优"]):
            return "task"
        if any(kw in message_lower for kw in ["基准测试", "benchmark", "性能测试", "算法对比"]):
            return "benchmark"
        if any(kw in message_lower for kw in ["分析", "结果", "查看"]):
            return "analysis"
        if any(kw in message_lower for kw in ["对比", "比较"]):
            return "compare"
        
        if self.use_llm:
            return self._classify_with_llm(message)
        return "chat"
    
    def _classify_with_llm(self, message: str) -> str:
        """使用LLM分类"""
        try:
            prompt = self.CLASSIFICATION_PROMPT.format(message=message)
            messages = [{"role": "user", "content": prompt}]
            
            result = self.client.chat(messages, temperature=0.1, max_tokens=10)
            
            if result:
                result = result.strip().lower()
                if result in ["task", "chat", "benchmark", "analysis", "compare"]:
                    return result
        except Exception as e:
            logger.error(f"LLM分类失败: {e}")
        
        return "chat"


class AgentCore:
    """Agent核心处理器 - 稳定版"""

    def __init__(self):
        self.llm_client = ZhipuClient(
            api_key=ZHITU_API_KEY,
            base_url=ZHITU_BASE_URL,
            model=ZHITU_MODEL
        )
        self.llm_name = "智谱AI"
        
        self.classifier = MessageClassifier(self.llm_client)
        
        self.system_state = {
            "status": "ready",
            "last_command": None,
            "current_route": None,
            "total_distance": None,
            "timestamp": datetime.now().isoformat()
        }
        
        self.request_count = 0
        self.error_count = 0
        
        # Connect
        if self.llm_client.test_connection():
            logger.info(f"{self.llm_name} API连接成功")
        else:
            logger.warning(f"{self.llm_name} API连接失败，将使用备用模式")
    
    def process_message(self, message: str) -> Dict:
        """处理用户消息 - 统一入口"""
        self.request_count += 1
        logger.info(f"[{self.request_count}] 处理消息: {message}")
        
        try:
            self.system_state["last_command"] = message
            
            message_type = self.classifier.classify(message)
            logger.info(f"消息分类: {message_type}")
            
            if message_type == "task":
                return self._handle_task(message)
            elif message_type == "benchmark":
                return self._handle_benchmark(message)
            else:
                return self._handle_chat(message)
                
        except Exception as e:
            self.error_count += 1
            logger.error(f"处理消息异常: {e}", exc_info=True)
            return {
                "success": False,
                "type": "error",
                "message": f"处理失败: {str(e)}"
            }
    
    def _handle_task(self, message: str) -> Dict:
        """Handle task command"""
        try:
            # Extract task count
            num_match = re.search(r'(\d+)\s*个?', message)
            num_tasks = int(num_match.group(1)) if num_match else CONFIG["default_tasks"]
            num_tasks = max(CONFIG["min_tasks"], min(num_tasks, CONFIG["max_tasks"]))
            
            return {
                "success": True,
                "type": "task",
                "message": f"收到任务请求：规划{num_tasks}个配送点",
                "data": {
                    "num_tasks": num_tasks,
                    "status": "pending"
                }
            }
        except Exception as e:
            logger.error(f"处理任务失败: {e}")
            return {
                "success": False,
                "type": "error",
                "message": f"任务处理失败: {str(e)}"
            }
    
    def _handle_benchmark(self, message: str) -> Dict:
        """处理基准测试请求"""
        try:
            num_match = re.search(r'(\d+)\s*个?', message)
            num_nodes = int(num_match.group(1)) if num_match else 20
            num_nodes = max(5, min(num_nodes, 50))
            
            return {
                "success": True,
                "type": "benchmark",
                "message": f"准备运行{num_nodes}节点基准测试",
                "data": {
                    "num_nodes": num_nodes,
                    "algorithms": ["nn", "ga", "sa", "aco"]
                }
            }
        except Exception as e:
            logger.error(f"处理基准测试失败: {e}")
            return {
                "success": False,
                "type": "error",
                "message": f"基准测试请求失败: {str(e)}"
            }
    
    def _handle_chat(self, message: str) -> Dict:
        """处理一般对话"""
        try:
            if not self.llm_client.api_key:
                return {
                    "success": True,
                    "type": "chat",
                    "message": "你好！我是物流调度助手。我可以帮你规划配送路线或运行基准测试。"
                }
            
            messages = [
                {"role": "system", "content": "你是物流调度系统的智能助手，用简洁友好的中文回复。"},
                {"role": "user", "content": message}
            ]
            
            response = self.llm_client.chat(messages, temperature=0.7, max_tokens=500)
            
            return {
                "success": True,
                "type": "chat",
                "message": response or "我理解你的问题，但需要更多信息来帮助你。"
            }
        except Exception as e:
            logger.error(f"对话处理失败: {e}")
            return {
                "success": True,
                "type": "chat",
                "message": "抱歉，我暂时无法处理你的请求。请稍后再试。"
            }


# InitializeAgent
agent = None
try:
    agent = AgentCore()
    logger.info("Agent核心初始化成功")
except Exception as e:
    logger.error(f"Agent初始化失败: {e}", exc_info=True)
    raise


@app.route('/api/agent/message', methods=['POST'])
def handle_message():
    """统一消息处理接口"""
    try:
        data = request.json
        if not data or 'message' not in data:
            return jsonify({"success": False, "message": "缺少消息参数"}), 400
        
        result = agent.process_message(data['message'])
        return jsonify(result)
    except Exception as e:
        logger.error(f"处理消息异常: {e}")
        return jsonify({"success": False, "message": str(e)}), 500


@app.route('/api/agent/health', methods=['GET'])
def health_check():
    """健康检查接口"""
    try:
        is_healthy = monitor.check_health()
        return jsonify({
            "status": "healthy" if is_healthy else "degraded",
            "service": "AI Agent for Logistics Scheduling",
            "llm_provider": agent.llm_name if agent else "Unknown",
            "llm_model": agent.llm_client.model if agent and agent.llm_client else "Unknown",
            "llm_enabled": agent.llm_client.api_key is not None if agent and agent.llm_client else False,
            "request_count": agent.request_count if agent else 0,
            "error_count": agent.error_count if agent else 0,
            "timestamp": datetime.now().isoformat()
        })
    except Exception as e:
        logger.error(f"健康检查失败: {e}")
        return jsonify({
            "status": "unhealthy",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }), 500


@app.route('/api/agent/status', methods=['GET'])
def get_status():
    """获取详细状态"""
    try:
        return jsonify({
            "success": True,
            "agent_status": agent.system_state if agent else {},
            "llm_enabled": agent.llm_client.api_key is not None if agent and agent.llm_client else False,
            "request_count": agent.request_count if agent else 0,
            "error_count": agent.error_count if agent else 0,
            "timestamp": datetime.now().isoformat()
        })
    except Exception as e:
        logger.error(f"获取状态失败: {e}")
        return jsonify({
            "success": False,
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }), 500


def run_health_monitor():
    """后台健康监控线程"""
    while True:
        try:
            monitor.check_health()
            time.sleep(30)  # Check once
        except Exception as e:
            logger.error(f"Health monitor error: {e}")
            time.sleep(5)


if __name__ == '__main__':
    logger.info("=" * 60)
    logger.info("AI Agent Logistics Scheduling System - Stable Version")
    logger.info(f"Service running at: http://localhost:{CONFIG['agent_port']}")
    logger.info(f"LLM model: {agent.llm_name} - {agent.llm_client.model}")
    logger.info("=" * 60)
    
    # Start health monitor thread
    monitor_thread = threading.Thread(target=run_health_monitor, daemon=True)
    monitor_thread.start()
    logger.info("Health monitor thread started")
    
    # Start Flask service
    app.run(host="0.0.0.0", port=CONFIG["agent_port"], debug=False, threaded=True)
