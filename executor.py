"""
Metadata-Aware Executor Module
Uses complete metadata knowledge to execute actions without requiring visibility.

IMPORTANT CHANGE:
- Navigation now uses REAL movement (MoveAhead/RotateLeft/RotateRight) via env_utils.navigate_to_position/move_to_object
- NO TELEPORT is used anywhere.
"""

from env_utils import (
    get_object_by_type,
    get_agent_inventory,
    is_holding_object,
    get_distance_to_object,
    move_to_object,
    navigate_to_position,
    get_reachable_positions,
)
import time
from actions_config import get_all_actions

try:
    from config import NAVIGATION_CONFIG
    MAX_SEARCH_ROTATIONS = int(NAVIGATION_CONFIG.get("max_search_rotations", 8))
    ROT_DEGREES = float(NAVIGATION_CONFIG.get("rotation_degrees", 45))
except Exception:
    MAX_SEARCH_ROTATIONS = 8
    ROT_DEGREES = 45.0


class ActionExecutor:
    """
    Executes actions using complete metadata knowledge

    Key Features:
    - No visibility checks required - uses metadata positions
    - Direct navigation to objects via known locations (real movement, no teleport)
    - Accesses all objects in scene regardless of visibility
    """

    def __init__(self, controller):
        self.controller = controller
        self.thor_actions = set(get_all_actions())

    def capture_pose_state(self):
        """Snapshot agent posture/camera pose so temporary adjustments can be restored."""
        try:
            agent = self.controller.last_event.metadata.get("agent", {})
            standing = agent.get("isStanding", agent.get("standing", True))
            return {
                "standing": bool(True if standing is None else standing),
                "camera_horizon": float(agent.get("cameraHorizon", 0.0)),
                "position": {
                    "x": float(agent.get("position", {}).get("x", 0.0)),
                    "z": float(agent.get("position", {}).get("z", 0.0)),
                },
                "rotation_y": float(agent.get("rotation", {}).get("y", 0.0)),
            }
        except Exception:
            return {"standing": True, "camera_horizon": 0.0, "position": None, "rotation_y": 0.0}

    def restore_pose_state(self, pose_state):
        """Restore crouch/stand and camera horizon after helper-side pose changes."""
        if not isinstance(pose_state, dict):
            return
        try:
            pos = pose_state.get("position") or {}
            x = pos.get("x")
            z = pos.get("z")
            if x is not None and z is not None:
                navigate_to_position(self.controller, float(x), float(z), face_target=None)
            self._set_agent_yaw(pose_state.get("rotation_y", 0.0))
        except Exception:
            pass
        try:
            agent = self.controller.last_event.metadata.get("agent", {})
            current_standing = bool(agent.get("isStanding", agent.get("standing", True)))
            target_standing = bool(pose_state.get("standing", True))
            if current_standing != target_standing:
                action_name = "Stand" if target_standing else "Crouch"
                self.controller.step(action=action_name)
        except Exception:
            pass
        try:
            self._set_camera_horizon(pose_state.get("camera_horizon", 0.0))
        except Exception:
            pass

    def execute_action(self, action_dict):
        """Execute a single action"""
        action = action_dict.get('action')
        object_type = action_dict.get('objectType')
        target = action_dict.get('target')
        object_id = action_dict.get('objectId')

        ref = object_id or object_type or ""
        print(f"  ▶ {action} {ref} {target or ''}".strip())

        try:
            prep_ok, prep_msg = self._prepare_action_preconditions(action, action_dict)
            if not prep_ok:
                return False, prep_msg
            if prep_msg:
                print(f"  ↳ {prep_msg}")

            # ✅ NEW: explicit navigation actions (LLM can emit these)
            if action == "NavigateToObject":
                return self._navigate_to_object(object_type, object_id=object_id)

            if action == "NavigateToLocation":
                x = action_dict.get("x", None)
                z = action_dict.get("z", None)
                return self._navigate_to_location(x, z)

            # Existing robust actions
            if action == "PickupObject":
                return self._pickup_object(object_type, object_id=object_id)
            elif action == "PutObject":
                return self._put_object(object_type, target, object_id=object_id, receptacle_object_id=action_dict.get("receptacleObjectId"))
            elif action == "OpenObject":
                return self._open_object(object_type, object_id=object_id)
            elif action == "CloseObject":
                return self._close_object(object_type, object_id=object_id)
            elif action == "ToggleObjectOn":
                return self._toggle_object(object_type, True, object_id=object_id)
            elif action == "ToggleObjectOff":
                return self._toggle_object(object_type, False, object_id=object_id)
            elif action in self.thor_actions:
                return self._execute_generic_thor_action(action, action_dict)
            else:
                return False, f"Unknown action: {action}"

        except Exception as e:
            return False, f"Error: {str(e)}"

    def _prepare_action_preconditions(self, action: str, action_dict: dict):
        """
        Runtime guard for hand-state conflicts.
        Prevents avoidable failures by freeing hand when next action requires it.
        """
        if not action:
            return True, ""

        # Actions that naturally consume/use held object; no free-hand pre-stow.
        pass_actions = {"PutObject", "DropHandObject", "ThrowObject", "NavigateToObject", "NavigateToLocation"}
        if action in pass_actions:
            return True, ""

        # Conservative free-hand set to avoid harmful auto-stow insertions.
        # Most interactions in AI2-THOR can still run while holding an object.
        free_hand_actions = {"PickupObject"}

        if action == "SliceObject":
            return True, ""  # handled by _ensure_slice_tool_ready

        if action not in free_hand_actions:
            return True, ""

        inventory = get_agent_inventory(self.controller)
        if not inventory:
            return True, ""

        held = str(inventory[0].get("objectType", ""))
        if action == "PickupObject":
            target_obj = str(action_dict.get("objectType", ""))
            if target_obj and held == target_obj:
                return False, f"Already holding {held}; skip redundant PickupObject"

        freed, msg = self._free_hand_with_best_effort()
        if not freed:
            return False, f"{action} requires free hand; {msg}"
        return True, f"Freed hand (was holding {held})"

    def _execute_generic_thor_action(self, action: str, action_dict: dict):
        """Execute any catalogued AI2-THOR action with best-effort parameter mapping."""
        # Actions that generally require an object target.
        targeted_actions = {
            "OpenObject", "CloseObject", "ToggleObjectOn", "ToggleObjectOff",
            "BreakObject", "SliceObject", "UseUpObject", "DirtyObject", "CleanObject",
            "FillObjectWithLiquid", "EmptyLiquidFromObject", "CookObject",
            "PushObject", "PullObject"
        }

        if action in targeted_actions:
            obj_type = action_dict.get("objectType")
            object_id = action_dict.get("objectId")
            if not obj_type and not object_id:
                return False, f"{action} requires objectType or objectId"
            obj_type = self._normalize_target_object_for_action(action, obj_type) if obj_type else obj_type

            if action == "SliceObject":
                ok, prep_msg = self._ensure_slice_tool_ready()
                if not ok:
                    return False, prep_msg

            required_flag_by_action = {
                "OpenObject": "openable",
                "CloseObject": "openable",
                "ToggleObjectOn": "toggleable",
                "ToggleObjectOff": "toggleable",
                "BreakObject": "breakable",
                "SliceObject": "sliceable",
                "FillObjectWithLiquid": "canFillWithLiquid",
                "EmptyLiquidFromObject": "isFilled",
            }
            required_flag = required_flag_by_action.get(action)

            candidates = []
            if object_id:
                exact = self._get_object_by_id(object_id)
                if not exact:
                    return False, f"objectId {object_id} not in scene"
                candidates = [exact]
                if not obj_type:
                    obj_type = str(exact.get("objectType", ""))
            else:
                candidates = self._ranked_object_candidates(
                    object_type=obj_type,
                    require_pickupable=False,
                    exclude_picked=False
                )
                if not candidates:
                    return False, f"{obj_type} not in scene"

            last_error = f"{action} could not be completed for {obj_type}"
            for obj in candidates:
                if action == "SliceObject" and obj.get("isSliced", False):
                    last_error = f"{obj_type} is already sliced"
                    continue
                if required_flag and not obj.get(required_flag, False):
                    last_error = f"{obj_type} is not {required_flag}"
                    continue
                if not move_to_object(self.controller, obj, threshold=1.5, face_object=True):
                    last_error = f"Cannot reach {obj_type}"
                    continue
                payload = self._build_action_payload(action, action_dict, object_id=obj.get("objectId"))
                ok, msg = self._step_with_visibility_retry(action, payload, obj_type)
                if ok:
                    return True, msg
                last_error = msg
            return False, last_error

        if action in {"DropHandObject", "ThrowObject"}:
            payload = self._build_action_payload(action, action_dict)
            ev = self.controller.step(**payload)
            if ev.metadata.get("lastActionSuccess", False):
                return True, f"{action} success"
            return False, f"{action} failed: {ev.metadata.get('errorMessage', 'Unknown')}"

        if action in {"Teleport", "TeleportFull"}:
            payload = self._build_action_payload(action, action_dict)
            if payload.get("x") is None or payload.get("z") is None:
                return False, f"{action} requires x and z"
            ev = self.controller.step(**payload)
            if ev.metadata.get("lastActionSuccess", False):
                return True, f"{action} success"
            return False, f"{action} failed: {ev.metadata.get('errorMessage', 'Unknown')}"

        # Direct action passthrough for movement/look/perception/scene APIs.
        payload = self._build_action_payload(action, action_dict)
        ev = self.controller.step(**payload)
        if ev.metadata.get("lastActionSuccess", False):
            return True, f"{action} success"
        return False, f"{action} failed: {ev.metadata.get('errorMessage', 'Unknown')}"

    def _build_action_payload(self, action: str, action_dict: dict, object_id: str = None):
        """Map planner step dict into controller.step kwargs."""
        payload = {"action": action}
        common_keys = {"forceAction", "manualInteract", "autoSimulation"}
        action_specific_keys = {
            "NavigateToLocation": {"x", "y", "z"},
            "Teleport": {"x", "y", "z", "rotation", "horizon", "standing"},
            "TeleportFull": {"x", "y", "z", "rotation", "horizon", "standing"},
            "RotateLeft": {"degrees"},
            "RotateRight": {"degrees"},
            "LookUp": {"degrees"},
            "LookDown": {"degrees"},
            "MoveAhead": {"moveMagnitude"},
            "MoveBack": {"moveMagnitude"},
            "MoveLeft": {"moveMagnitude"},
            "MoveRight": {"moveMagnitude"},
            "ThrowObject": {"moveMagnitude"},
            "OpenObject": {"openness"},
            "PutObject": {"receptacleObjectId", "objectId"},
            "PickupObject": {"objectId"},
            "DropHandObject": set(),
            "NavigateToObject": {"objectId"},
        }
        passthrough_keys = common_keys.union(action_specific_keys.get(action, {"objectId"}))
        for key in passthrough_keys:
            if key in action_dict and action_dict[key] is not None:
                payload[key] = action_dict[key]

        # This AI2-THOR build expects PutObject(destination) as objectId.
        if action == "PutObject" and action_dict.get("receptacleObjectId") and not object_id:
            payload.pop("receptacleObjectId", None)
            payload["objectId"] = action_dict["receptacleObjectId"]

        if object_id:
            payload["objectId"] = object_id

        return payload

    def _normalize_target_object_for_action(self, action: str, object_type: str) -> str:
        """
        Normalize planner-emitted object type for specific actions.
        Example: SliceObject on 'BreadSliced' should target 'Bread'.
        """
        if action == "SliceObject" and isinstance(object_type, str):
            if object_type.endswith("Sliced") and len(object_type) > len("Sliced"):
                return object_type[:-len("Sliced")]
        return object_type

    def _ensure_slice_tool_ready(self):
        """Ensure the agent is holding a knife-like tool before SliceObject."""
        inventory = get_agent_inventory(self.controller)
        if inventory:
            held = str(inventory[0].get("objectType", ""))
            if held in {"Knife", "ButterKnife"}:
                return True, f"Holding {held}"

            # Free hand to acquire slicing tool.
            put_ok = False
            for recep in self._all_objects():
                if not recep.get("receptacle", False):
                    continue
                if recep.get("openable", False) and not recep.get("isOpen", False):
                    continue
                if not move_to_object(self.controller, recep, threshold=1.5, face_object=True):
                    continue
                ev = self.controller.step(action="PutObject", objectId=recep.get("objectId"), forceAction=True)
                if ev.metadata.get("lastActionSuccess", False):
                    put_ok = True
                    break

            if not put_ok:
                ev = self.controller.step(action="DropHandObject", forceAction=True)
                if not ev.metadata.get("lastActionSuccess", False):
                    return False, f"SliceObject requires knife, but could not free hand from {held}"

        for tool in ("Knife", "ButterKnife"):
            ok, msg = self._pickup_object(tool)
            if ok:
                return True, msg

        return False, "SliceObject requires holding Knife/ButterKnife, but none is available"

    def _step_with_visibility_retry(self, action: str, payload: dict, object_type: str):
        """Retry object interaction after rotating to find visible/interactable target."""
        event = self.controller.step(**payload)
        if event.metadata.get("lastActionSuccess", False):
            return True, f"{action} {object_type} success"

        error = event.metadata.get("errorMessage", "Unknown")
        lower_error = str(error).lower()
        if "not found within the specified visibility" in lower_error:
            self._rotate_search_for_object(object_type)
            visible_obj = self._best_visible_object(object_type)
            if visible_obj:
                # Re-approach the visible candidate before retrying interaction.
                move_to_object(self.controller, visible_obj, threshold=1.0, face_object=True)
                retry_payload = dict(payload)
                retry_payload["objectId"] = visible_obj["objectId"]
                retry_payload["forceAction"] = True
                retry = self.controller.step(**retry_payload)
                if retry.metadata.get("lastActionSuccess", False):
                    return True, f"{action} {object_type} success"
                error = retry.metadata.get("errorMessage", error)

        # Final forceAction retry for transient interaction misses.
        if not payload.get("forceAction", False):
            final_payload = dict(payload)
            final_payload["forceAction"] = True
            final = self.controller.step(**final_payload)
            if final.metadata.get("lastActionSuccess", False):
                return True, f"{action} {object_type} success"
            error = final.metadata.get("errorMessage", error)

        # Deterministic fallback: move to known interactable poses and retry.
        obj_id = payload.get("objectId")
        if obj_id:
            ok, pose_error = self._retry_from_interactable_poses(action, payload, obj_id)
            if ok:
                return True, f"{action} {object_type} success"
            if pose_error:
                error = pose_error

        return False, f"{action} failed: {error}"

    def _retry_from_interactable_poses(self, action: str, payload: dict, object_id: str):
        """
        Try AI2-THOR-provided interactable poses for an object, then retry action.
        This handles cases where the object exists but current pose is not interactable.
        """
        original_pose = self.capture_pose_state()
        try:
            ev = self.controller.step(action="GetInteractablePoses", objectId=object_id)
            poses = ev.metadata.get("actionReturn", []) if ev.metadata.get("lastActionSuccess", False) else []
            if not poses:
                poses = self._fallback_interactable_poses(object_id)
            if not poses:
                return False, ""

            # Try a limited number of poses for stability/speed.
            for pose in poses[:8]:
                x = pose.get("x")
                z = pose.get("z")
                if x is None or z is None:
                    continue

                moved = navigate_to_position(
                    self.controller,
                    float(x),
                    float(z),
                    face_target=pose.get("faceTarget"),
                )
                if not moved:
                    continue

                if pose.get("rotation") is not None:
                    self._set_agent_yaw(pose.get("rotation"))
                self._set_camera_horizon(pose.get("horizon"))

                retry_payload = dict(payload)
                retry_payload["forceAction"] = True
                retry = self.controller.step(**retry_payload)
                if retry.metadata.get("lastActionSuccess", False):
                    return True, ""

            return False, "No interactable pose retry succeeded"
        except Exception as e:
            return False, ""
        finally:
            try:
                self.restore_pose_state(original_pose)
            except Exception:
                pass

    def _fallback_interactable_poses(self, object_id: str):
        """
        Best-effort pose synthesis when GetInteractablePoses is unavailable or empty.
        Use nearby reachable positions, face the object, and retry interaction.
        """
        obj = self._get_object_by_id(object_id)
        if not obj:
            return []

        obj_pos = obj.get("position") or {}
        ox = obj_pos.get("x")
        oz = obj_pos.get("z")
        if ox is None or oz is None:
            return []

        reachable = get_reachable_positions(self.controller)
        if not reachable:
            return []

        candidates = []
        for pos in reachable:
            x = pos.get("x")
            z = pos.get("z")
            if x is None or z is None:
                continue
            dist = ((float(x) - float(ox)) ** 2 + (float(z) - float(oz)) ** 2) ** 0.5
            if dist > 2.5:
                continue
            candidates.append({
                "x": float(x),
                "z": float(z),
                "rotation": None,
                "faceTarget": {"x": float(ox), "z": float(oz)},
                "horizon": 0.0,
                "_distance": dist,
            })

        candidates.sort(key=lambda p: p["_distance"])
        for candidate in candidates:
            candidate.pop("_distance", None)
        return candidates

    def _set_agent_yaw(self, rotation_val):
        """Rotate agent toward target yaw using configured rotation step."""
        if rotation_val is None:
            return
        if isinstance(rotation_val, dict):
            target = float(rotation_val.get("y", 0.0))
        else:
            target = float(rotation_val)

        for _ in range(24):
            current = float(self.controller.last_event.metadata["agent"]["rotation"]["y"])
            diff = (target - current + 540.0) % 360.0 - 180.0
            if abs(diff) <= ROT_DEGREES / 2.0:
                return
            if diff > 0:
                self.controller.step(action="RotateRight", degrees=ROT_DEGREES)
            else:
                self.controller.step(action="RotateLeft", degrees=ROT_DEGREES)

    def _set_camera_horizon(self, horizon_val):
        """Adjust camera horizon in small increments."""
        if horizon_val is None:
            return
        target = float(horizon_val)
        for _ in range(12):
            current = float(self.controller.last_event.metadata["agent"].get("cameraHorizon", 0.0))
            diff = target - current
            if abs(diff) <= 5.0:
                return
            if diff > 0:
                self.controller.step(action="LookDown", degrees=min(30.0, abs(diff)))
            else:
                self.controller.step(action="LookUp", degrees=min(30.0, abs(diff)))

    # ----------------------------
    # Navigation actions
    # ----------------------------

    def _navigate_to_object(self, object_type: str, object_id: str = None):
        """Navigate to an object using metadata position"""
        if not object_type and not object_id:
            return False, "NavigateToObject requires objectType or objectId"
        try:
            if object_id:
                obj = self._get_object_by_id(object_id)
                if not obj:
                    return False, f"{object_id} not in scene"
                candidates = [obj]
                if not object_type:
                    object_type = str(obj.get("objectType", object_id))
            else:
                candidates = self._ranked_object_candidates(
                    object_type=object_type,
                    require_pickupable=False,
                    exclude_picked=False
                )
                if not candidates:
                    return False, f"{object_type} not in scene"

            last_err = f"Cannot reach {object_type}"
            for obj in candidates[:8]:
                ok = move_to_object(self.controller, obj, threshold=1.5, face_object=True)
                if ok:
                    return True, f"Navigated near {object_type}"
                last_err = f"Cannot reach {object_type} instance {obj.get('objectId', '')}"
            return False, last_err
        except Exception as e:
            return False, f"Navigation failed: {str(e)}"

    def _navigate_to_location(self, x, z):
        """Navigate to a specific location"""
        if x is None or z is None:
            return False, "NavigateToLocation requires x and z"

        try:
            ok = navigate_to_position(self.controller, float(x), float(z), face_target=None)
            if ok:
                return True, f"Navigated to x={x}, z={z}"
            return False, "Cannot reach that location"
        except Exception as e:
            return False, f"Navigation failed: {str(e)}"

    # ----------------------------
    # Existing helpers (kept)
    # ----------------------------

    def _ensure_accessible(self, object_type):
        """
        Navigate to object using metadata position (no visibility check needed).
        Uses real navigation (no teleport).
        """
        obj = get_object_by_type(self.controller, object_type)
        if not obj:
            return None, f"{object_type} not in scene"

        try:
            distance = get_distance_to_object(self.controller, obj)

            if distance > 1.5:
                success = move_to_object(self.controller, obj, threshold=1.5, face_object=True)
                if not success:
                    return None, f"Cannot reach {object_type}"
                obj = get_object_by_type(self.controller, object_type)

            return obj, "OK"
        except Exception as e:
            return None, f"Error accessing {object_type}: {str(e)}"

    def _pickup_object(self, object_type, object_id: str = None):
        """Pick up an object using metadata knowledge"""
        inventory = get_agent_inventory(self.controller)
        if inventory:
            return False, f"Hands full (holding {inventory[0]['objectType']})"

        if object_id:
            exact = self._get_object_by_id(object_id)
            if not exact:
                return False, f"{object_id} not in scene"
            candidates = [exact]
            if not object_type:
                object_type = str(exact.get("objectType", object_id))
        else:
            candidates = self._ranked_object_candidates(
                object_type=object_type,
                require_pickupable=True,
                exclude_picked=True
            )
            if not candidates:
                return False, f"{object_type} not available to pick up"

        last_error = f"{object_type} could not be picked up"
        for candidate in candidates:
            ok, msg = self._pickup_candidate(object_type, candidate)
            if ok:
                return True, msg
            last_error = msg

        return False, last_error

    def _pickup_candidate(self, object_type: str, obj: dict):
        """Try to pick one specific object instance with containment-aware retries."""
        obj_id = obj.get("objectId")
        if not obj_id:
            return False, f"{object_type} has no objectId"

        try:
            # If object is likely inside closed containers, open path first.
            self._open_required_parent_containers(obj)

            # Re-fetch object after opening containers.
            obj = self._get_object_by_id(obj_id) or obj
            if obj.get("isPickedUp", False):
                return False, f"{object_type} already picked"
            if not obj.get("pickupable", False):
                return False, f"{object_type} cannot be picked up"

            if not move_to_object(self.controller, obj, threshold=1.0, face_object=True):
                return False, f"Cannot reach {object_type}"

            payload = self._build_action_payload("PickupObject", {"forceAction": False}, object_id=obj_id)
            ok, msg = self._step_with_visibility_retry("PickupObject", payload, object_type)
            if ok:
                return True, f"Picked up {object_type}"
            return False, f"Pickup failed: {msg}"
        except Exception as e:
            return False, f"Pickup exception: {str(e)}"

    def _all_objects(self):
        return self.controller.last_event.metadata.get("objects", [])

    def _choose_stow_receptacle(self):
        preferred = [
            "CounterTop", "DiningTable", "CoffeeTable", "Desk",
            "Cabinet", "Shelf", "Sink", "SinkBasin"
        ]
        objs = self._all_objects()
        by_type = {}
        for o in objs:
            by_type.setdefault(str(o.get("objectType", "")), []).append(o)
        for t in preferred:
            if t in by_type and by_type[t]:
                # Prefer open or non-openable receptacle instance.
                for inst in by_type[t]:
                    if not inst.get("receptacle", False):
                        continue
                    if inst.get("openable", False) and not inst.get("isOpen", False):
                        continue
                    return inst
                return by_type[t][0]

        for o in objs:
            if o.get("receptacle", False):
                if o.get("openable", False) and not o.get("isOpen", False):
                    continue
                return o
        return None

    def _free_hand_with_best_effort(self):
        inventory = get_agent_inventory(self.controller)
        if not inventory:
            return True, "already free"

        recep = self._choose_stow_receptacle()
        if recep:
            try:
                move_to_object(self.controller, recep, threshold=1.5, face_object=True)
                if recep.get("openable", False) and not recep.get("isOpen", False):
                    self.controller.step(action="OpenObject", objectId=recep.get("objectId"), forceAction=True)
                ev = self.controller.step(action="PutObject", objectId=recep.get("objectId"), forceAction=True)
                if ev.metadata.get("lastActionSuccess", False):
                    return True, f"placed held object on {recep.get('objectType')}"
            except Exception:
                pass

        # Last resort
        ev = self.controller.step(action="DropHandObject", forceAction=True)
        if ev.metadata.get("lastActionSuccess", False):
            return True, "dropped held object safely"
        return False, f"failed to stow/drop held object: {ev.metadata.get('errorMessage', 'unknown')}"

    def _get_object_by_id(self, object_id: str):
        for obj in self._all_objects():
            if obj.get("objectId") == object_id:
                return obj
        return None

    def _closed_parent_containers(self, obj: dict):
        """
        Return closed openable parents from outer->inner.
        parentReceptacles often lists nested receptacles; open outer first.
        """
        parent_ids = obj.get("parentReceptacles", []) or []
        if not parent_ids:
            return []

        closed = []
        for parent_id in parent_ids:
            parent = self._get_object_by_id(parent_id)
            if not parent:
                continue
            if parent.get("openable", False) and not parent.get("isOpen", False):
                closed.append(parent)
        return closed

    def _open_required_parent_containers(self, obj: dict):
        """Navigate/open all closed parent containers that block target access."""
        for parent in self._closed_parent_containers(obj):
            move_to_object(self.controller, parent, threshold=1.5, face_object=True)
            if parent.get("isOpen", False):
                continue
            self.controller.step(action="OpenObject", objectId=parent["objectId"])

    def _ranked_object_candidates(self, object_type: str, require_pickupable: bool, exclude_picked: bool):
        """Rank same-type object instances by practical accessibility."""
        candidates = []
        for obj in self._all_objects():
            if obj.get("objectType") != object_type:
                continue
            if require_pickupable and not obj.get("pickupable", False):
                continue
            if exclude_picked and obj.get("isPickedUp", False):
                continue

            closed_parent_count = len(self._closed_parent_containers(obj))
            visible_penalty = 0 if obj.get("visible", False) else 1
            distance = get_distance_to_object(self.controller, obj)
            score = (closed_parent_count, visible_penalty, distance)
            candidates.append((score, obj))

        candidates.sort(key=lambda x: x[0])
        return [obj for _, obj in candidates]

    def _best_visible_object(self, object_type: str):
        visibles = [
            obj for obj in self._all_objects()
            if obj.get("objectType") == object_type and obj.get("visible", False)
        ]
        if not visibles:
            return None
        return min(visibles, key=lambda o: get_distance_to_object(self.controller, o))

    def _rotate_search_for_object(self, object_type: str):
        """Rotate in place to make nearby target objects visible."""
        for _ in range(MAX_SEARCH_ROTATIONS):
            if self._best_visible_object(object_type):
                return
            ev = self.controller.step(action="RotateRight", degrees=45)
            if not ev.metadata.get("lastActionSuccess", False):
                return

    def _put_object(self, object_type, target, object_id: str = None, receptacle_object_id: str = None):
        """Put object on a receptacle using metadata knowledge"""
        inventory = get_agent_inventory(self.controller)
        if not inventory:
            return False, "Not holding any object"
        held_type = str(inventory[0]['objectType'])
        expected = object_type or held_type
        if held_type != expected:
            return False, f"Not holding {expected}"

        if receptacle_object_id:
            receptacle = self._get_object_by_id(receptacle_object_id)
            msg = "OK" if receptacle else f"{receptacle_object_id} not in scene"
            if receptacle and not move_to_object(self.controller, receptacle, threshold=1.5, face_object=True):
                receptacle = None
                msg = f"Cannot reach receptacle {receptacle_object_id}"
        else:
            receptacle, msg = self._ensure_accessible(target)
        if not receptacle:
            return False, msg

        if not receptacle.get("receptacle", False):
            return False, f"{target or receptacle.get('objectType')} is not a receptacle"

        try:
            # If receptacle can be opened, ensure it is open before put.
            if receptacle.get("openable", False) and not receptacle.get("isOpen", False):
                self.controller.step(action="OpenObject", objectId=receptacle["objectId"], forceAction=True)

            payload = self._build_action_payload(
                "PutObject",
                {"forceAction": False, "receptacleObjectId": receptacle["objectId"]}
            )
            ok, msg = self._step_with_visibility_retry("PutObject", payload, target or receptacle.get("objectType"))
            if ok:
                return True, f"Placed {expected} on {target or receptacle.get('objectType')}"
            return False, f"Place failed: {msg}"
        except Exception as e:
            return False, f"Put exception: {str(e)}"

    def _open_object(self, object_type, object_id: str = None):
        """Open a container using metadata knowledge"""
        return self._execute_generic_thor_action("OpenObject", {"objectType": object_type, "objectId": object_id})

    def _close_object(self, object_type, object_id: str = None):
        """Close a container using metadata knowledge"""
        return self._execute_generic_thor_action("CloseObject", {"objectType": object_type, "objectId": object_id})

    def _toggle_object(self, object_type, turn_on: bool, object_id: str = None):
        """Toggle a device on/off using metadata knowledge"""
        action_name = "ToggleObjectOn" if turn_on else "ToggleObjectOff"
        return self._execute_generic_thor_action(action_name, {"objectType": object_type, "objectId": object_id})


def execute_plan(controller, plan, record_callback=None):
    """
    Execute a complete action plan.

    Backwards-compatible:
    - existing calls: execute_plan(controller, plan) still work
    - new optional record_callback(step_dict) lets memory module log actions
    """
    if not plan:
        return False, "Empty plan"

    executor = ActionExecutor(controller)
    original_pose = executor.capture_pose_state()

    try:
        for i, action_dict in enumerate(plan, 1):
            print(f"\n[Step {i}/{len(plan)}]")

            if callable(record_callback):
                try:
                    record_callback(action_dict)
                except Exception as e:
                    print(f"⚠️ Warning: Failed to record action: {e}")

            success, message = executor.execute_action(action_dict)

            if success:
                print(f"  ✓ {message}")
            else:
                print(f"  ✗ {message}")
                return False, f"Failed at step {i}: {message}"

            time.sleep(0.05)

        return True, "Plan completed successfully"
    finally:
        executor.restore_pose_state(original_pose)
