import math
from typing import Dict, List, Optional, Tuple

# Try to read navigation params from config.py if present
try:
    from config import NAVIGATION_CONFIG, THOR_CONFIG
    ROT_DEG = float(NAVIGATION_CONFIG.get("rotation_degrees", 45))
    STEP_SIZE = float(NAVIGATION_CONFIG.get("movement_step", THOR_CONFIG.get("grid_size", 0.25)))
except Exception:
    ROT_DEG = 45.0
    STEP_SIZE = 0.25


# -------------------------------------------------------------------
# Object lookup helpers (omniscient via metadata)
# -------------------------------------------------------------------

def get_visible_object(controller, object_type):
    """Get a visible object by type"""
    try:
        for obj in controller.last_event.metadata["objects"]:
            if obj["objectType"] == object_type and obj.get("visible", False):
                return obj
    except Exception:
        pass
    return None

def get_object_by_type(controller, object_type):
    """Get any object of given type regardless of visibility"""
    try:
        for obj in controller.last_event.metadata["objects"]:
            if obj["objectType"] == object_type:
                return obj
    except Exception:
        pass
    return None

def get_all_object_types(controller):
    """Get all object types in scene"""
    try:
        return set(obj["objectType"] for obj in controller.last_event.metadata["objects"])
    except Exception:
        return set()


# -------------------------------------------------------------------
# Inventory helpers
# -------------------------------------------------------------------

def get_agent_inventory(controller):
    """Get items in agent inventory"""
    try:
        return controller.last_event.metadata.get("inventoryObjects", [])
    except Exception:
        return []

def is_holding_object(controller, object_type):
    """Check if agent is holding a specific object type"""
    try:
        inventory = get_agent_inventory(controller)
        return any(obj["objectType"] == object_type for obj in inventory)
    except Exception:
        return False


# -------------------------------------------------------------------
# State helpers
# -------------------------------------------------------------------

def get_object_state(controller, object_id):
    """Get complete state of an object"""
    try:
        for obj in controller.last_event.metadata["objects"]:
            if obj["objectId"] == object_id:
                return obj
    except Exception:
        pass
    return None

def is_object_open(obj):
    """Check if object is open"""
    try:
        return obj.get("isOpen", False)
    except Exception:
        return False

def is_object_visible(controller, obj):
    """Check if object is visible"""
    try:
        return obj.get("visible", False)
    except Exception:
        return False


# -------------------------------------------------------------------
# Geometry helpers
# -------------------------------------------------------------------

def get_distance_to_object(controller, obj):
    """Calculate distance to object"""
    try:
        agent_pos = controller.last_event.metadata["agent"]["position"]
        obj_pos = obj["position"]
        return math.sqrt(
            (agent_pos["x"] - obj_pos["x"])**2 +
            (agent_pos["z"] - obj_pos["z"])**2
        )
    except Exception:
        return float('inf')

def _yaw_to_face(from_pos: Dict, to_pos: Dict) -> float:
    """
    Compute yaw rotation (degrees) to face target on XZ plane.
    AI2-THOR convention:
      yaw 0 faces +Z, 90 faces +X, 180 faces -Z, 270 faces -X
    """
    try:
        dx = to_pos["x"] - from_pos["x"]
        dz = to_pos["z"] - from_pos["z"]
        yaw = math.degrees(math.atan2(dx, dz))
        return yaw % 360.0
    except Exception:
        return 0.0

def _wrap_angle(deg: float) -> float:
    """Normalize angle to [0, 360)"""
    deg = deg % 360.0
    if deg < 0:
        deg += 360.0
    return deg

def _pos_key(p: Dict, ndigits: int = 3) -> Tuple[float, float]:
    """Convert position to rounded tuple key"""
    try:
        return (round(float(p["x"]), ndigits), round(float(p["z"]), ndigits))
    except Exception:
        return (0.0, 0.0)

def _heuristic(a: Tuple[float,float], b: Tuple[float,float]) -> float:
    """Euclidean distance heuristic"""
    try:
        return math.hypot(a[0]-b[0], a[1]-b[1])
    except Exception:
        return 0.0


# -------------------------------------------------------------------
# Navigation (NO TELEPORT): plan on reachable grid + execute MoveAhead/Rotate
# -------------------------------------------------------------------

def get_reachable_positions(controller) -> List[Dict]:
    """Get list of reachable positions"""
    try:
        event = controller.step(action="GetReachablePositions")
        return event.metadata.get("actionReturn", []) or []
    except Exception:
        return []

def _build_graph(reachable: List[Dict], step_size: float) -> Dict[Tuple[float,float], List[Tuple[float,float]]]:
    """Build navigation graph from reachable positions"""
    try:
        nodes = {_pos_key(p): p for p in reachable}
        node_keys = set(nodes.keys())

        # 4-neighborhood (cardinal moves)
        offsets = [
            (step_size, 0.0),
            (-step_size, 0.0),
            (0.0, step_size),
            (0.0, -step_size),
        ]

        adj: Dict[Tuple[float,float], List[Tuple[float,float]]] = {}
        for k in node_keys:
            neighs = []
            for dx, dz in offsets:
                nk = (round(k[0] + dx, 3), round(k[1] + dz, 3))
                if nk in node_keys:
                    neighs.append(nk)
            adj[k] = neighs
        return adj
    except Exception:
        return {}

def _closest_node(target_x: float, target_z: float, nodes: List[Dict]) -> Optional[Tuple[float,float]]:
    """Find closest node to target position"""
    try:
        if not nodes:
            return None
        return min((_pos_key(p) for p in nodes), key=lambda k: (k[0]-target_x)**2 + (k[1]-target_z)**2)
    except Exception:
        return None

def _astar_path(start: Tuple[float,float], goal: Tuple[float,float], adj: Dict[Tuple[float,float], List[Tuple[float,float]]]) -> Optional[List[Tuple[float,float]]]:
    """A* pathfinding"""
    try:
        import heapq
        open_heap = []
        heapq.heappush(open_heap, (0.0, start))
        came_from: Dict[Tuple[float,float], Tuple[float,float]] = {}
        g = {start: 0.0}

        while open_heap:
            _, cur = heapq.heappop(open_heap)
            if cur == goal:
                # reconstruct
                path = [cur]
                while cur in came_from:
                    cur = came_from[cur]
                    path.append(cur)
                path.reverse()
                return path

            for nb in adj.get(cur, []):
                tentative = g[cur] + _heuristic(cur, nb)
                if tentative < g.get(nb, float("inf")):
                    came_from[nb] = cur
                    g[nb] = tentative
                    f = tentative + _heuristic(nb, goal)
                    heapq.heappush(open_heap, (f, nb))
        return None
    except Exception:
        return None

def _rotate_to_yaw(controller, desired_yaw: float, rot_step: float = ROT_DEG, max_turns: int = 30) -> bool:
    """Rotate agent to desired yaw angle"""
    try:
        desired_yaw = _wrap_angle(desired_yaw)

        for _ in range(max_turns):
            cur_yaw = _wrap_angle(controller.last_event.metadata["agent"]["rotation"]["y"])
            diff = (desired_yaw - cur_yaw + 540.0) % 360.0 - 180.0  # in [-180, 180)

            if abs(diff) <= rot_step / 2.0:
                return True

            if diff > 0:
                ev = controller.step(action="RotateRight", degrees=rot_step)
            else:
                ev = controller.step(action="RotateLeft", degrees=rot_step)

            if not ev.metadata.get("lastActionSuccess", False):
                return False

        return False
    except Exception:
        return False

def _move_ahead(controller, steps: int = 1) -> bool:
    """Move agent ahead multiple steps"""
    try:
        for _ in range(steps):
            ev = controller.step(action="MoveAhead", moveMagnitude=STEP_SIZE)
            if not ev.metadata.get("lastActionSuccess", False):
                return False
        return True
    except Exception:
        return False

def navigate_to_position(controller, target_x: float, target_z: float, face_target: Optional[Dict] = None) -> bool:
    """
    Navigate using MoveAhead/Rotate* (no teleport) to nearest reachable position to (target_x, target_z).
    Optionally face a target at the end (dict with x,z).
    """
    try:
        reachable = get_reachable_positions(controller)
        if not reachable:
            return False

        start_pos = controller.last_event.metadata["agent"]["position"]
        start = _closest_node(float(start_pos["x"]), float(start_pos["z"]), reachable)
        goal = _closest_node(float(target_x), float(target_z), reachable)
        if start is None or goal is None:
            return False

        if start == goal:
            if face_target is not None:
                yaw = _yaw_to_face({"x": start[0], "z": start[1]}, face_target)
                return _rotate_to_yaw(controller, yaw)
            return True

        adj = _build_graph(reachable, STEP_SIZE)
        path = _astar_path(start, goal, adj)
        if not path or len(path) < 2:
            return False

        # Execute along path
        for i in range(1, len(path)):
            cur = path[i-1]
            nxt = path[i]
            dx = round(nxt[0] - cur[0], 3)
            dz = round(nxt[1] - cur[1], 3)

            # Determine desired yaw based on move direction
            if abs(dx) > abs(dz):
                desired_yaw = 90.0 if dx > 0 else 270.0
            else:
                desired_yaw = 0.0 if dz > 0 else 180.0

            if not _rotate_to_yaw(controller, desired_yaw):
                return False
            if not _move_ahead(controller, 1):
                return False

        # Face target (e.g., object) if requested
        if face_target is not None:
            agent_pos = controller.last_event.metadata["agent"]["position"]
            yaw = _yaw_to_face(agent_pos, face_target)
            if not _rotate_to_yaw(controller, yaw):
                return False

        return True
    except Exception:
        return False

def move_to_object(controller, obj, threshold: float = 1.5, face_object: bool = True) -> bool:
    """
    Navigate near an object using metadata position (works even if invisible).
    Uses real navigation (MoveAhead/Rotate*), NOT teleport.
    """
    try:
        if obj is None:
            return False

        if get_distance_to_object(controller, obj) <= threshold:
            return True

        pos = obj["position"]
        face_target = {"x": pos["x"], "z": pos["z"]} if face_object else None
        return navigate_to_position(controller, pos["x"], pos["z"], face_target=face_target)
    except Exception:
        return False