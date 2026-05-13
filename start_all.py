"""
项目启动脚本 - 启动所有服务
"""
import os
import sys
import subprocess
import time
import signal
import atexit

def get_project_root():
    return os.path.dirname(os.path.abspath(__file__))

def get_src_path(*paths):
    return os.path.join(get_project_root(), "src", *paths)

class Service:
    def __init__(self, name, command, cwd=None):
        self.name = name
        self.command = command
        self.cwd = cwd or get_project_root()
        self.process = None

    def start(self):
        print(f"Starting {self.name}...")
        try:
            self.process = subprocess.Popen(
                self.command,
                cwd=self.cwd,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT
            )
            print(f"  {self.name} started (PID: {self.process.pid})")
            return True
        except Exception as e:
            print(f"  Failed to start {self.name}: {e}")
            return False

    def stop(self):
        if self.process:
            print(f"Stopping {self.name}...")
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()

def main():
    print("=" * 60)
    print("TSP Benchmark System - Starting All Services")
    print("=" * 60)

    root = get_project_root()

    services = [
        Service("TSP Service (port 5001)",
                f'python "{get_src_path("core", "tsp.py")}"'),
        Service("Benchmark API (port 5002)",
                f'python "{get_src_path("benchmarks", "benchmark_api.py")}"'),
        Service("Agent Service (port 5000)",
                f'python "{get_src_path("core", "agent.py")}"'),
        Service("SUMO Visualization (port 5555)",
                f'python "{get_src_path("visualization", "highlight_1_fixed.py")}"'),
        Service("UI Application",
                f'python "{get_src_path("ui", "UI_new.py")}"'),
    ]

    running = []
    for i, s in enumerate(services):
        if s.start():
            running.append(s)
            if s.name == "SUMO Visualization (port 5555)":
                time.sleep(5)
            else:
                time.sleep(2)

    def shutdown():
        print("\n\nShutting down...")
        for s in running:
            s.stop()
        print("All services stopped.")

    signal.signal(signal.SIGINT, lambda s, f: shutdown())
    signal.signal(signal.SIGTERM, lambda s, f: shutdown())

    print("\n" + "=" * 60)
    print("All services started!")
    print("=" * 60)
    print("\nServices:")
    for s in running:
        print(f"  • {s.name}")
    print("\nPress Ctrl+C to stop all services")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        shutdown()

if __name__ == "__main__":
    main()
