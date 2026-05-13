"""
SUMO 路径高亮模块 - 修复版
修复了原版的问题：
1. 修复了仿真循环在某些情况下提前退出的问题
2. 改进了消息处理的健壮性
3. 增加了调试输出
"""

import traci
import traci.constants as tc
import threading
import queue
import zmq
import time
import sys
import math

# Configuration area ====================
SUMO_CFG = r"DCC_simulation.sumocfg"
ZMQ_PORT = 5555
DEPOT_ID = "candidate_357"
SUMO_BINARY = "sumo-gui"
BEGIN_TIME = "0"      # Start immediately
END_TIME = None       # Run indefinitely
# =================================================

# Variables
msg_queue = queue.Queue()
running = True

def listener_thread():
    """后台线程：监听Agent推送的JSON消息"""
    global running
    context = zmq.Context()
    socket = context.socket(zmq.PULL)
    socket.bind(f"tcp://*:{ZMQ_PORT}")
    print(f"[监听线程] 已启动，等待Agent连接 (端口 {ZMQ_PORT})...")

    while running:
        try:
            # Timeout to avoid blocking
            poller = zmq.Poller()
            poller.register(socket, zmq.POLLIN)

            # Wait 1 second
            events = dict(poller.poll(1000))

            if socket in events:
                message = socket.recv_json()
                msg_queue.put(message)
                print(f"[Listener thread] Received data route_id={message.get('route_id', 'N/A')}, queue size: {msg_queue.qsize()}")
        except zmq.Again:
            # Continue loop
            continue
        except Exception as e:
            if running:
                print(f"[监听线程] 错误: {e}")

    socket.close()
    context.term()
    print("[监听线程] 已停止")

def get_point_coordinates(node_id):
    """根据node_id获取POI坐标"""
    try:
        return traci.poi.getPosition(node_id)
    except traci.TraCIException:
        print(f"  警告: POI '{node_id}' 不存在")
        return None

def find_edge_from_point(x, y):
    """将坐标映射到最近的道路"""
    road = traci.simulation.convertRoad(x, y)
    if road:
        return road[0]
    else:
        print(f"  警告: 坐标 ({x:.1f}, {y:.1f}) 不在任何道路上")
        return None

def clear_old_highlights():
    """清除旧的高亮"""
    for poly_id in traci.polygon.getIDList():
        if poly_id.startswith("temp_point_") or poly_id.startswith("route_poly_"):
            try:
                traci.polygon.remove(poly_id)
            except:
                pass

def set_view_to_points(points_info):
    """根据点坐标调整视图"""
    if not points_info:
        return
    xs = [p[0] for p in points_info]
    ys = [p[1] for p in points_info]
    minx, maxx = min(xs), max(xs)
    miny, maxy = min(ys), max(ys)
    margin = 50
    try:
        traci.gui.setBoundary("View #0", minx-margin, miny-margin, maxx+margin, maxy+margin)
        print("✅ 视图已调整至路径区域")
    except Exception as e:
        print(f"  视图调整失败: {e}")

def highlight_points(node_ids, color=(255, 255, 0, 255)):
    """高亮显示配送点 - 更精细的渲染"""
    highlighted = 0
    import math
    for node_id in node_ids:
        if node_id == DEPOT_ID:
            continue
        xy = get_point_coordinates(node_id)
        if xy:
            try:
                radius = 30
                shape = []
                for angle in range(0, 360, 15):
                    rad = math.radians(angle)
                    shape.append((xy[0] + radius * math.cos(rad), xy[1] + radius * math.sin(rad)))
                poly_id = f"temp_point_{node_id}"
                traci.polygon.add(poly_id, shape, color=color, fill=True, layer=5)
                highlighted += 1
            except Exception as e:
                print(f"  点 {node_id} 高亮失败: {e}")
    print(f"  高亮了 {highlighted} 个配送点, 颜色={color}")
    return highlighted

def highlight_route_with_color(edges, color, route_idx, is_best=False):
    """用指定颜色高亮一条路径的边，支持半透明，最优路线更粗"""
    if len(color) == 3:
        color = list(color) + [128]
    elif len(color) == 4:
        color = list(color)
    else:
        color = [255, 0, 0, 128]

    line_width = 8 if is_best else 4

    for edge_id in set(edges):
        poly_id = f"route_poly_{route_idx}_{edge_id}"
        try:
            traci.polygon.remove(poly_id)
        except traci.TraCIException:
            pass

        try:
            lane_count = traci.edge.getLaneNumber(edge_id)
            if lane_count == 0:
                continue
            lane0_id = f"{edge_id}_0"
            shape = traci.lane.getShape(lane0_id)
            if shape and len(shape) > 1:
                traci.polygon.add(poly_id, shape, color=tuple(color), fill=False,
                                  lineWidth=line_width, layer=10)
        except traci.TraCIException as e:
            print(f"  无法为边 '{edge_id}' 添加多边形: {e}")

    print(f"  高亮了 {len(set(edges))} 条边, 颜色={color[:3]}, 线宽={line_width}")

def process_agent_data(data):
    """处理Agent推送的多路线数据 - 只显示最优路径"""
    try:
        routes = data.get('routes', [])
        winner = data.get('winner', '')

        if not routes:
            print("[处理] 错误: routes为空")
            return False

        print(f"\n[处理] 收到 {len(routes)} 条路线，获胜者: {winner}")

        print("[处理] 清除旧高亮...")
        clear_old_highlights()

        best_route = next((r for r in routes if r.get('algorithm') == winner), None)
        if not best_route:
            best_route = routes[0]
            print(f"[处理] 未找到获胜路线，使用第一条路线")

        algo_name = best_route.get('algorithm', 'Best Route')
        order = best_route.get('order', [])
        color = (255, 0, 0, 255)

        print(f"[处理] 只显示最优路线: {algo_name}")
        print(f"[处理] 节点列表: {order}")

        points_info = []
        for node_id in order:
            xy = get_point_coordinates(node_id)
            if xy is None:
                continue
            edge_id = find_edge_from_point(xy[0], xy[1])
            points_info.append((xy[0], xy[1], edge_id, node_id))

        if len(points_info) < 2:
            print(f"[处理] 有效点数少于2，跳过")
            return False

        route_edges = []
        print(f"[处理] 计算路径边...")
        for i in range(len(points_info) - 1):
            from_edge = points_info[i][2]
            to_edge = points_info[i + 1][2]
            if from_edge is None or to_edge is None:
                continue
            try:
                found_route = traci.simulation.findRoute(from_edge, to_edge)
                if found_route.edges:
                    route_edges.extend(found_route.edges)
            except Exception as e:
                print(f"  路径计算失败: {e}")

        if route_edges:
            highlight_route_with_color(route_edges, color, 0, is_best=True)
            print(f"[处理] 高亮了 {len(set(route_edges))} 条边")

        highlight_points(order, color=(255, 255, 0, 255))
        set_view_to_points(points_info)

        print(f"\n[处理] 完成！已显示最优路线: {algo_name}")
        return True

    except Exception as e:
        print(f"[处理] 异常: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    global running

    print("=" * 60)
    print("SUMO 路径高亮模块 (增强版)")
    print("=" * 60)

    # Listener thread
    listener = threading.Thread(target=listener_thread, daemon=False)
    listener.start()
    print("[Main thread] Listener thread started")

    # Wait for listener to be ready
    time.sleep(2)

    # Start SUMO
    print("[Main thread] Starting SUMO...")
    try:
        sumo_cmd = [SUMO_BINARY, "-c", SUMO_CFG, "--start"]
        if BEGIN_TIME:
            sumo_cmd.extend(["--begin", BEGIN_TIME])
        if END_TIME:
            sumo_cmd.extend(["--end", END_TIME])
        traci.start(sumo_cmd)
        print(f"[Main thread] SUMO started, command: {' '.join(sumo_cmd)}")
    except Exception as e:
        print(f"[Main thread] SUMO start failed: {e}")
        running = False
        listener.join()
        return

    # Check POI
    poi_ids = traci.poi.getIDList()
    print(f"[Main thread] SUMO has {len(poi_ids)} POIs")

    # Loop
    step = 0
    last_msg_time = time.time()
    last_processed_msg = None

    try:
        while running:
            # Process messages
            while not msg_queue.empty():
                try:
                    agent_data = msg_queue.get_nowait()
                    route_id = agent_data.get('route_id', 'N/A')

                    # Process message
                    if route_id != last_processed_msg:
                        print(f"\n[Main thread] Processing new message route_id={route_id}")
                        process_agent_data(agent_data)
                        last_processed_msg = route_id
                        last_msg_time = time.time()
                    else:
                        print(f"[Main thread] Skip duplicate message route_id={route_id}")
                except queue.Empty:
                    break

            # Run simulation step
            try:
                traci.simulationStep()
                step += 1
            except traci.TraCIException as e:
                print(f"[Main thread] Simulation step exception: {e}")
                break

            # Print status
            if step % 500 == 0:
                print(f"[Simulation] Time={traci.simulation.getTime():.1f}, Step={step}")

            # Exit on idle timeout
            if time.time() - last_msg_time > 600 and step > 100:
                print("[Main thread] Idle timeout, simulation ended")
                break

            time.sleep(0.01)

    except KeyboardInterrupt:
        print("\n[Main thread] User interrupted")
    finally:
        print(f"\n[Main thread] Simulation ended, total {step} steps")
        running = False
        traci.close()

    # End
    listener.join(timeout=5)
    print("[主线程] 已退出")

if __name__ == "__main__":
    main()
