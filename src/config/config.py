# Configuration file
"""
AI Agent Logistics Scheduling System - Configuration File
Sensitive information is configured through environment variables, please refer to .env.example file
"""

import os
from dotenv import load_dotenv

load_dotenv()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

ZHITU_API_KEY = os.getenv("ZHITU_API_KEY", "d2a7ed63a43749d7b2a24ad418d924e7.1wh9E1JQY7zx8Xyc")
ZHITU_BASE_URL = os.getenv("ZHITU_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")
ZHITU_MODEL = os.getenv("ZHITU_MODEL", "glm-4-flash")

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "zhitu")

if LLM_PROVIDER == "zhitu":
    if not ZHITU_API_KEY:
        raise ValueError("ZHITU_API_KEY环境变量未设置")
elif not DEEPSEEK_API_KEY:
    raise ValueError("DEEPSEEK_API_KEY环境变量未设置，请在.env文件或系统环境变量中配置")

AGENT_PORT = 5000
TSP_SERVICE_PORT = 5001
SUMO_SERVICE_PORT = 5002

TSP_SERVICE_URL = "http://localhost:5001"
SUMO_SERVICE_URL = "http://localhost:5002"
AGENT_SERVICE_URL = "http://localhost:5000"

SUMO_NET_FILE = "data/net.xml"
POI_DATA_FILE = "data/cleaned_poi.csv"
TSP_PROBLEM_FILE = "data/tsp_problem.tsp"

NETWORK_BOUNDARY = {
    "x_min": 0,
    "x_max": 7099.88,
    "y_min": 0,
    "y_max": 5359.80
}

TSP_ALGORITHM = "Genetic"
MAX_TSP_RUNTIME = 5
MAX_DELIVERY_POINTS = 50

AGENT_CONFIG = {
    "max_tasks": 100,
    "min_tasks": 1,
    "default_tasks": 20,
    "llm_timeout": 60
}
