"""
SUMO TraCI集成模块
真正的SUMO通信实现
"""

import traci
import sumolib
from sumolib import checkBinary
import threading
import time
import logging
from typing import Dict, List, Optional, Tuple
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SUMOController:
    """SUMO控制器 - 使用TraCI真正控制SUMO"""
    
    def __init__(self, sumo_config: str = "run_with_points.sumocfg", use_gui: bool = True):
        self.sumo_config = sumo_config
        self.use_gui = use_gui
        self.running = False
        self.sumo_thread = None
        self.current_route = None
        self.highlighted_pois = []
        self.highlighted_edges = []
        self.step_count = 0
        
    def start(self) -> bool:
        """启动SUMO仿真"""
        if self.running:
            logger.warning("SUMO已在运行中")
            return True
        
        try:
            if self.use_gui:
                sumo_binary = checkBinary("sumo-gui")
            else:
                sumo_binary = checkBinary("sumo")
            
            traci.start([sumo_binary, "-c", self.sumo_config, "--start"])
            self.running = True
            self.step_count = 0
            
            logger.info(f"✓ SUMO仿真已启动: {self.sumo_config}")
            logger.info(f"✓ 网络边界: {traci.simulation.getNetBoundary()}")
            logger.info(f"✓ POI数量: {len(traci.poi.getIDList())}")
            
            return True
            
        except Exception as e:
            logger.error(f"✗ 启动SUMO失败: {e}")
            return False
    
    def stop(self):
        """停止SUMO仿真"""
        if not self.running:
            return
        
        self.running = False
        try:
            traci.close()
            logger.info("✓ SUMO仿真已停止")
        except Exception as e:
            logger.error(f"停止SUMO时出错: {e}")
    
    def simulation_step(self) -> bool:
        """执行一步仿真"""
        if not self.running:
            return False
        
        try:
            traci.simulationStep()
            self.step_count += 1
            return True
        except Exception as e:
            logger.error(f"仿真步骤失败: {e}")
            return False
    
    def run_simulation(self, steps: Optional[int] = None, delay: float = 0.1):
        """运行仿真（可选步数）"""
        step = 0
        while self.running:
            if steps and step >= steps:
                break
            
            if not self.simulation_step():
                break
            
            step += 1
            if delay > 0:
                time.sleep(delay)
    
    def highlight_route(self, node_ids: List[str], edges: Optional[List[List[str]]] = None) -> Dict:
        """
        在SUMO中高亮路径
        通过修改POI颜色来高亮任务点
        
        Args:
            node_ids: 节点ID列表（POI ID）
            edges: 边列表（可选）
        
        Returns:
            操作结果
        """
        if not self.running:
            return {
                "success": False,
                "message": "SUMO未运行"
            }
        
        try:
            # Clear previous highlight
            self.clear_highlight()
            
            # Get all POIs
            all_pois = traci.poi.getIDList()
            
            highlighted_count = 0
            not_found = []
            
            # Highlight nodes (POIs)
            for i, node_id in enumerate(node_ids):
                if node_id in all_pois:
                    # Get current position
                    pos = traci.poi.getPosition(node_id)
                    
                    # Set up color
                    if i == 0 or i == len(node_ids) - 1:  # depot
                        traci.poi.setColor(node_id, (255, 0, 0, 255))  # Red
                        traci.poi.setWidth(node_id, 30)
                        traci.poi.setHeight(node_id, 30)
                        logger.info(f"  Highlight depot: {node_id} (Red)")
                    else:
                        traci.poi.setColor(node_id, (0, 255, 0, 255))  # Green
                        traci.poi.setWidth(node_id, 25)
                        traci.poi.setHeight(node_id, 25)
                    
                    highlighted_count += 1
                    self.highlighted_pois.append(node_id)
                else:
                    not_found.append(node_id)
            
            # Connect lines (using polygon)
            if len(node_ids) > 1:
                for i in range(len(node_ids) - 1):
                    from_node = node_ids[i]
                    to_node = node_ids[i + 1]
                    
                    try:
                        # Get positions of two POIs
                        from_pos = traci.poi.getPosition(from_node)
                        to_pos = traci.poi.getPosition(to_node)
                        
                        # Connect line
                        polygon_id = f"path_line_{i}"
                        
                        # Line from from_node to to_node
                        shape = [from_pos, to_pos]
                        
                        # Add polygon (line)
                        traci.polygon.add(
                            polygon_id,
                            shape,
                            color=(0, 100, 255, 255),  # Blue
                            fill=False,
                            lineWidth=3.0
                        )
                        
                        self.highlighted_edges.append(polygon_id)
                        logger.info(f"  Draw path: {from_node} → {to_node}")
                        
                    except Exception as e:
                        logger.warning(f"  无法绘制路径 {from_node} → {to_node}: {e}")
            
            self.current_route = {
                "node_ids": node_ids,
                "edges": edges,
                "highlighted_count": highlighted_count,
                "timestamp": datetime.now().isoformat()
            }
            
            logger.info(f"✓ Path highlight success: {highlighted_count}/{len(node_ids)} nodes")
            if not_found:
                logger.warning(f"  Nodes not found: {not_found[:5]}...")
            
            return {
                "success": True,
                "message": f"Path highlight success: {highlighted_count} nodes",
                "highlighted_count": highlighted_count,
                "not_found": not_found,
                "total_nodes": len(node_ids)
            }
            
        except Exception as e:
            logger.error(f"Path highlight failed: {e}")
            return {
                "success": False,
                "message": str(e)
            }
    
    def clear_highlight(self):
        """Clear all highlights"""
        try:
            # Restore POI original color (red)
            for poi_id in self.highlighted_pois:
                try:
                    traci.poi.setColor(poi_id, (255, 0, 0, 255))
                    traci.poi.setWidth(poi_id, 20)
                    traci.poi.setHeight(poi_id, 20)
                except:
                    pass
            
            # Clear polygon path lines
            for polygon_id in self.highlighted_edges:
                try:
                    traci.polygon.remove(polygon_id)
                except:
                    pass
            
            self.highlighted_pois = []
            self.highlighted_edges = []
            self.current_route = None
            
            logger.info("✓ Path highlight cleared")
            
        except Exception as e:
            logger.error(f"Clear highlight failed: {e}")
    
    def get_poi_info(self, poi_id: str) -> Optional[Dict]:
        """Get POI information"""
        try:
            if poi_id in traci.poi.getIDList():
                return {
                    "id": poi_id,
                    "position": traci.poi.getPosition(poi_id),
                    "color": traci.poi.getColor(poi_id),
                    "type": traci.poi.getType(poi_id)
                }
        except:
            pass
        return None
    
    def get_all_pois(self) -> List[str]:
        """Get all POI IDs"""
        try:
            return list(traci.poi.getIDList())
        except:
            return []
    
    def find_route_between_points(self, from_poi_id: str, to_poi_id: str) -> Dict:
        """
        计算两点之间的路径（使用SUMO的路径规划）
        
        Args:
            from_poi_id: 起点POI ID
            to_poi_id: Destination POI ID
        
        Returns:
            Path information including edges list, distance, etc.
        """
        try:
            # Get POI positions
            from_pos = traci.poi.getPosition(from_poi_id)
            to_pos = traci.poi.getPosition(to_poi_id)
            
            # Find nearest junction
            from_junction = self._find_nearest_junction(from_pos)
            to_junction = self._find_nearest_junction(to_pos)
            
            logger.info(f"Calculate path: {from_poi_id} → {to_poi_id}")
            logger.info(f"  Start junction: {from_junction}")
            logger.info(f"  End junction: {to_junction}")
            
            if not from_junction or not to_junction:
                return {
                    "success": False,
                    "message": "Cannot find nearest junction"
                }
            
            # Try to find connected combinations
            from_edges = self._find_all_connected_edges(from_junction)
            to_edges = self._find_all_connected_edges(to_junction)
            
            if not from_edges or not to_edges:
                logger.warning(f"Cannot find connected edge: {from_poi_id} → {to_poi_id}")
                return {
                    "success": False,
                    "message": "Cannot find path"
                }
            
            # Try all edge combinations to find a connected one
            route = None
            for from_edge in from_edges:
                for to_edge in to_edges:
                    try:
                        r = traci.simulation.findRoute(from_edge, to_edge)
                        if r and r.edges:
                            route = r
                            logger.info(f"  Found path: {from_edge} → {to_edge}, {len(r.edges)} edges")
                            break
                    except:
                        pass
                if route:
                    break
            
            if not route or not route.edges:
                logger.warning(f"Cannot find path: {from_poi_id} → {to_poi_id}")
                return {
                    "success": False,
                    "message": "Cannot find path"
                }
            
            if route and route.edges:
                edges = list(route.edges)
                
                # Accumulate edge lengths
                total_distance = 0
                edge_details = []
                for edge_id in edges:
                    try:
                        edge_length = traci.edge.getLength(edge_id)
                        total_distance += edge_length
                        edge_details.append({
                            "edge_id": edge_id,
                            "length": edge_length
                        })
                    except:
                        pass
                
                result = {
                    "success": True,
                    "from_poi": from_poi_id,
                    "to_poi": to_poi_id,
                    "from_junction": from_junction,
                    "to_junction": to_junction,
                    "edges": edges,
                    "edge_count": len(edges),
                    "total_distance": round(total_distance, 2),
                    "edge_details": edge_details,
                    "travel_time": route.travelTime
                }
                
                logger.info(f"✓ Found path: {len(edges)} edges, distance {total_distance:.2f} meters")
                return result
            else:
                logger.warning(f"✗ Cannot find path: {from_poi_id} → {to_poi_id}")
                return {
                    "success": False,
                    "message": "Cannot find path"
                }
                
        except Exception as e:
            logger.error(f"Calculate path failed: {e}")
            return {
                "success": False,
                "message": str(e)
            }
    
    def _find_nearest_junction(self, position: Tuple[float, float]) -> Optional[str]:
        """
        找到距离给定位置最近的junction
        
        Args:
            position: (x, y) 坐标
        
        Returns:
            junction ID
        """
        try:
            junctions = traci.junction.getIDList()
            
            if not junctions:
                return None
            
            min_distance = float('inf')
            nearest_junction = None
            
            x, y = position
            
            for junction_id in junctions:
                try:
                    jx, jy = traci.junction.getPosition(junction_id)
                    distance = ((x - jx) ** 2 + (y - jy) ** 2) ** 0.5
                    
                    if distance < min_distance:
                        min_distance = distance
                        nearest_junction = junction_id
                        
                except:
                    pass
            
            return nearest_junction
            
        except Exception as e:
            logger.error(f"查找最近junction失败: {e}")
            return None
    
    def _find_all_connected_edges(self, junction_id: str) -> List[str]:
        """找到连接到这个junction的所有edge"""
        try:
            all_edges = traci.edge.getIDList()
            connected_edges = []
            
            for edge_id in all_edges:
                try:
                    edge_from = traci.edge.getFromJunction(edge_id)
                    edge_to = traci.edge.getToJunction(edge_id)
                    if edge_from == junction_id or edge_to == junction_id:
                        connected_edges.append(edge_id)
                except:
                    pass
            
            return connected_edges
        except Exception as e:
            logger.error(f"查找连接的edge失败: {e}")
            return []
    
    def find_routes_for_path(self, node_ids: List[str]) -> Dict:
        """
        为整个路径计算所有相邻节点之间的边
        
        Args:
            node_ids: 节点ID列表
        
        Returns:
            完整的路径信息，包含所有边
        """
        try:
            all_edges = []
            edge_details = []
            total_distance = 0
            
            for i in range(len(node_ids) - 1):
                from_node = node_ids[i]
                to_node = node_ids[i + 1]
                
                logger.info(f"计算路径段: {from_node} → {to_node}")
                
                route_result = self.find_route_between_points(from_node, to_node)
                
                if route_result["success"]:
                    all_edges.extend(route_result["edges"])
                    total_distance += route_result["total_distance"]
                    edge_details.append({
                        "from": from_node,
                        "to": to_node,
                        "edges": route_result["edges"],
                        "distance": route_result["total_distance"]
                    })
                else:
                    logger.warning(f"  Cannot find: {from_node} → {to_node}")
            
            # May have overlapping edges
            unique_edges = []
            seen = set()
            for edge in all_edges:
                if edge not in seen:
                    unique_edges.append(edge)
                    seen.add(edge)
            
            result = {
                "success": True,
                "node_ids": node_ids,
                "all_edges": all_edges,
                "unique_edges": unique_edges,
                "edge_count": len(all_edges),
                "unique_edge_count": len(unique_edges),
                "total_distance": round(total_distance, 2),
                "segment_details": edge_details
            }
            
            logger.info(f"✓ Path calculation complete: {len(node_ids)} nodes, {len(unique_edges)} unique edges")
            return result
            
        except Exception as e:
            logger.error(f"Calculate complete path failed: {e}")
            return {
                "success": False,
                "message": str(e)
            }
    
    def highlight_route_with_real_edges(self, node_ids: List[str]) -> Dict:
        """
        Highlight route (using real SUMO edges)
        Highlight nodes in SUMO and draw real path edges
        
        Args:
            node_ids: List of node IDs
        """
        try:
            # Clear previous highlight first
            self.clear_highlight()
            
            # Real path
            route_result = self.find_routes_for_path(node_ids)
            
            if not route_result["success"]:
                return route_result
            
            # Highlight nodes (POIs)
            all_pois = traci.poi.getIDList()
            highlighted_count = 0
            
            for i, node_id in enumerate(node_ids):
                if node_id in all_pois:
                    if i == 0 or i == len(node_ids) - 1:  # depot
                        traci.poi.setColor(node_id, (255, 0, 0, 255))
                        traci.poi.setWidth(node_id, 30)
                        traci.poi.setHeight(node_id, 30)
                    else:
                        traci.poi.setColor(node_id, (0, 255, 0, 255))
                        traci.poi.setWidth(node_id, 25)
                        traci.poi.setHeight(node_id, 25)
                    
                    highlighted_count += 1
                    self.highlighted_pois.append(node_id)
            
            # Real edges - use polygon to draw path
            unique_edges = route_result["unique_edges"]
            
            # Get edge geometry and draw polygon
            for edge_id in unique_edges:
                try:
                    # Get edge shape
                    shape = traci.edge.getShape(edge_id)
                    if shape and len(shape) >= 2:
                        # Use polygon to draw edge shape
                        polygon_id = f"edge_{edge_id}"
                        traci.polygon.add(
                            polygon_id,
                            shape,
                            color=(0, 100, 255, 255),  # Blue
                            fill=True,
                            lineWidth=2.0
                        )
                        self.highlighted_edges.append(polygon_id)
                except Exception as e:
                    pass  # Silently skip edges that cannot be highlighted
            
            # Real edge highlight
            
            self.current_route = {
                "node_ids": node_ids,
                "edge_count": route_result["edge_count"],
                "unique_edge_count": route_result["unique_edge_count"],
                "total_distance": route_result["total_distance"],
                "highlighted_pois": highlighted_count,
                "timestamp": datetime.now().isoformat()
            }
            
            logger.info(f"✓ Path highlight complete: {highlighted_count} nodes, {len(unique_edges)} edges")
            
            return {
                "success": True,
                "message": f"Path highlight complete: {highlighted_count} nodes, {len(unique_edges)} edges",
                "highlighted_count": highlighted_count,
                "edge_count": route_result["edge_count"],
                "unique_edge_count": route_result["unique_edge_count"],
                "total_distance": route_result["total_distance"]
            }
            
        except Exception as e:
            logger.error(f"Highlight path failed: {e}")
            return {
                "success": False,
                "message": str(e)
            }
    
    def get_status(self) -> Dict:
        """Get SUMO status"""
        return {
            "running": self.running,
            "step_count": self.step_count,
            "current_route": self.current_route,
            "highlighted_pois": len(self.highlighted_pois),
            "highlighted_edges": len(self.highlighted_edges),
            "total_pois": len(self.get_all_pois()) if self.running else 0
        }
    
    def add_vehicle(self, vehicle_id: str, route_id: str, depart_time: float = 0):
        """添加车辆"""
        try:
            traci.vehicle.add(vehicle_id, route_id, depart=depart_time)
            logger.info(f"✓ 添加车辆: {vehicle_id}")
            return True
        except Exception as e:
            logger.error(f"添加车辆失败: {e}")
            return False
    
    def get_vehicle_position(self, vehicle_id: str) -> Optional[Tuple[float, float]]:
        """获取车辆位置"""
        try:
            return traci.vehicle.getPosition(vehicle_id)
        except:
            return None


class SUMOControllerSingleton:
    """SUMO控制器单例"""
    _instance: Optional[SUMOController] = None
    _lock = threading.Lock()
    
    @classmethod
    def get_instance(cls, sumo_config: str = "run_with_points.sumocfg", use_gui: bool = True) -> SUMOController:
        """获取SUMO控制器实例"""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = SUMOController(sumo_config, use_gui)
        return cls._instance
    
    @classmethod
    def reset_instance(cls):
        """重置实例"""
        if cls._instance:
            cls._instance.stop()
            cls._instance = None


if __name__ == "__main__":
    # Test code
    print("=" * 60)
    print("SUMO TraCI Integration Test")
    print("=" * 60)
    
    # Create controller
    controller = SUMOController(sumo_config="run_with_points.sumocfg", use_gui=True)
    
    # Start SUMO
    if controller.start():
        print("\nWaiting for SUMO to load...")
        time.sleep(2)
        
        # Get all POIs
        pois = controller.get_all_pois()
        print(f"\nFound {len(pois)} POIs")
        print(f"First 5 POIs: {pois[:5]}")
        
        # Test highlight route
        if len(pois) >= 5:
            test_route = pois[:5]
            print(f"\nTest highlight route: {test_route}")
            result = controller.highlight_route(test_route)
            print(f"Result: {result}")
            
            # Run simulation
            print("\nRunning simulation...")
            for i in range(100):
                controller.simulation_step()
                time.sleep(0.05)
            
            # Clear highlight
            print("\nClear highlight...")
            controller.clear_highlight()
            
            # Run a few steps
            for i in range(50):
                controller.simulation_step()
                time.sleep(0.05)
        
        # Stop SUMO
        controller.stop()
    
    print("\nTest complete")
