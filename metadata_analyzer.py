"""
Smart Metadata Analyzer
Extracts all necessary information from scene metadata to enable minimal planning
"""

from locations_config import get_likely_locations

class MetadataAnalyzer:
    """Analyzes scene metadata to provide complete context for planning"""
    
    def __init__(self, controller):
        self.controller = controller
        self.scene_objects = {}
        self.agent_inventory = []
        self.object_locations = {}
        self.object_states = {}
        self.receptacle_contents = {}
        
    def analyze_scene(self):
        """
        Perform complete scene analysis
        Returns dict with all necessary planning information
        """
        event = self.controller.last_event
        metadata = event.metadata
        
        # Reset state
        self.scene_objects = {}
        self.agent_inventory = []
        self.object_locations = {}
        self.object_states = {}
        self.receptacle_contents = {}
        
        # Get agent inventory
        self.agent_inventory = metadata.get("inventoryObjects", [])
        
        # Analyze all objects
        for obj in metadata["objects"]:
            obj_type = obj["objectType"]
            obj_id = obj["objectId"]
            
            # Store object reference
            if obj_type not in self.scene_objects:
                self.scene_objects[obj_type] = []
            self.scene_objects[obj_type].append(obj)
            
            # Track object states
            self.object_states[obj_id] = {
                "type": obj_type,
                "visible": obj.get("visible", False),
                "pickupable": obj.get("pickupable", False),
                "isPickedUp": obj.get("isPickedUp", False),
                "receptacle": obj.get("receptacle", False),
                "openable": obj.get("openable", False),
                "isOpen": obj.get("isOpen", False),
                "toggleable": obj.get("toggleable", False),
                "isToggled": obj.get("isToggled", False),
                "breakable": obj.get("breakable", False),
                "sliceable": obj.get("sliceable", False),
                "cookable": obj.get("cookable", False),
                "dirtyable": obj.get("dirtyable", False),
                "canFillWithLiquid": obj.get("canFillWithLiquid", False),
                "canBeUsedUp": obj.get("canBeUsedUp", False),
                "isBroken": obj.get("isBroken", False),
                "isSliced": obj.get("isSliced", False),
                "isCooked": obj.get("isCooked", False),
                "isDirty": obj.get("isDirty", False),
                "isFilled": obj.get("isFilled", False),
                "parentReceptacles": obj.get("parentReceptacles", []),
                "position": obj["position"]
            }
            
            # Track what's inside receptacles
            if obj.get("receptacle"):
                self.receptacle_contents[obj_type] = []
            
            # Track object locations (parent receptacles)
            parent_receptacles = obj.get("parentReceptacles", [])
            if parent_receptacles:
                # Object is inside something
                for parent_id in parent_receptacles:
                    parent_name = self._get_object_type_from_id(parent_id, metadata["objects"])
                    if parent_name:
                        if parent_name not in self.receptacle_contents:
                            self.receptacle_contents[parent_name] = []
                        self.receptacle_contents[parent_name].append(obj_type)
                        
                self.object_locations[obj_type] = parent_receptacles
        
        return self._create_analysis_summary()
    
    def _get_object_type_from_id(self, obj_id, all_objects):
        """Get object type from object ID"""
        for obj in all_objects:
            if obj["objectId"] == obj_id:
                return obj["objectType"]
        return None
    
    def _create_analysis_summary(self):
        """Create a structured summary of the analysis"""
        visible_counts = {}
        type_states = {}
        open_containers = []
        object_instances = {}

        for obj_type, objs in self.scene_objects.items():
            visible_counts[obj_type] = sum(1 for obj in objs if obj.get("visible", False))
            type_states[obj_type] = {
                "pickupable": any(obj.get("pickupable", False) for obj in objs),
                "openable": any(obj.get("openable", False) for obj in objs),
                "toggleable": any(obj.get("toggleable", False) for obj in objs),
                "receptacle": any(obj.get("receptacle", False) for obj in objs),
                "sliceable": any(obj.get("sliceable", False) for obj in objs),
                "cookable": any(obj.get("cookable", False) for obj in objs),
                "canFillWithLiquid": any(obj.get("canFillWithLiquid", False) for obj in objs),
                "isOpen": any(obj.get("isOpen", False) for obj in objs),
                "isToggled": any(obj.get("isToggled", False) for obj in objs),
                "isDirty": any(obj.get("isDirty", False) for obj in objs),
                "isFilled": any(obj.get("isFilled", False) for obj in objs),
                "isCooked": any(obj.get("isCooked", False) for obj in objs),
                "isSliced": any(obj.get("isSliced", False) for obj in objs),
            }
            if type_states[obj_type]["openable"] and type_states[obj_type]["isOpen"]:
                open_containers.append(obj_type)

            ranked = sorted(
                objs,
                key=lambda obj: (
                    0 if obj.get("visible", False) else 1,
                    0 if not obj.get("isPickedUp", False) else 1,
                    len(obj.get("parentReceptacles", []) or []),
                )
            )
            compact_instances = []
            for obj in ranked[:3]:
                compact_instances.append({
                    "objectId": obj.get("objectId"),
                    "position": obj.get("position"),
                    "visible": bool(obj.get("visible", False)),
                    "pickupable": bool(obj.get("pickupable", False)),
                    "openable": bool(obj.get("openable", False)),
                    "toggleable": bool(obj.get("toggleable", False)),
                    "receptacle": bool(obj.get("receptacle", False)),
                    "sliceable": bool(obj.get("sliceable", False)),
                    "cookable": bool(obj.get("cookable", False)),
                    "isOpen": bool(obj.get("isOpen", False)),
                    "isToggled": bool(obj.get("isToggled", False)),
                    "parentReceptacles": obj.get("parentReceptacles", []) or [],
                })
            object_instances[obj_type] = compact_instances

        return {
            "inventory": [obj["objectType"] for obj in self.agent_inventory],
            "available_objects": list(self.scene_objects.keys()),
            "object_locations": self.object_locations,
            "receptacle_contents": self.receptacle_contents,
            "object_states": self.object_states,
            "type_states": type_states,
            "visible_objects": visible_counts,
            "open_containers": open_containers,
            "object_instances": object_instances,
        }
    
    def find_object_path(self, target_object):
        """
        Find the complete path to access an object
        Returns: dict with access path and required actions
        """
        if target_object not in self.scene_objects:
            return None
        
        obj = self.scene_objects[target_object][0]
        obj_id = obj["objectId"]
        state = self.object_states[obj_id]
        
        # Check if already in inventory
        if self.agent_inventory and self.agent_inventory[0]["objectType"] == target_object:
            return {
                "object": target_object,
                "accessible": True,
                "in_inventory": True,
                "required_actions": []
            }
        
        # Check if object is already picked up by someone else
        if state["isPickedUp"]:
            return {
                "object": target_object,
                "accessible": False,
                "reason": "already_picked_up",
                "required_actions": []
            }
        
        # Build access path
        required_actions = []
        parent_receptacles = state["parentReceptacles"]
        
        if parent_receptacles:
            # Object is inside container(s)
            for parent_id in parent_receptacles:
                parent_obj = self._get_object_from_id(parent_id)
                if parent_obj:
                    parent_state = self.object_states[parent_id]
                    
                    # Check if container is openable and closed
                    if parent_state["openable"] and not parent_state["isOpen"]:
                        required_actions.append({
                            "action": "OpenObject",
                            "objectType": parent_state["type"],
                            "reason": f"{target_object} is inside closed {parent_state['type']}"
                        })
        
        # Add pickup action
        required_actions.append({
            "action": "PickupObject",
            "objectType": target_object,
            "reason": f"retrieve {target_object}"
        })
        
        return {
            "object": target_object,
            "accessible": True,
            "in_inventory": False,
            "parent_containers": [self._get_object_type_from_id(pid, self.controller.last_event.metadata["objects"]) 
                                 for pid in parent_receptacles],
            "required_actions": required_actions
        }
    
    def _get_object_from_id(self, obj_id):
        """Get object dict from object ID"""
        for obj in self.controller.last_event.metadata["objects"]:
            if obj["objectId"] == obj_id:
                return obj
        return None
    
    def get_smart_receptacle(self, object_type, preferred_receptacles=None):
        """
        Find the best receptacle for placing an object
        Uses object type conventions and preferences
        """
        # Check preferred receptacles first
        if preferred_receptacles:
            for recep in preferred_receptacles:
                if recep in self.scene_objects:
                    return recep
        
        # Use likely locations from config
        likely_locations = get_likely_locations(object_type)
        for loc in likely_locations:
            if loc in self.scene_objects:
                return loc
        
        # Fallback to any receptacle
        for obj_type in self.scene_objects:
            if self.scene_objects[obj_type][0].get("receptacle"):
                return obj_type
        
        return None
    
    def is_inventory_empty(self):
        """Check if agent is holding anything"""
        return len(self.agent_inventory) == 0
    
    def get_held_object(self):
        """Get object type currently in hand"""
        if self.agent_inventory:
            return self.agent_inventory[0]["objectType"]
        return None
    
    def needs_container_opened(self, target_object):
        """Check if any container needs to be opened to access object"""
        if target_object not in self.scene_objects:
            return []
        
        obj = self.scene_objects[target_object][0]
        obj_id = obj["objectId"]
        state = self.object_states[obj_id]
        
        containers_to_open = []
        parent_receptacles = state["parentReceptacles"]
        
        for parent_id in parent_receptacles:
            parent_state = self.object_states.get(parent_id)
            if parent_state and parent_state["openable"] and not parent_state["isOpen"]:
                containers_to_open.append(parent_state["type"])
        
        return containers_to_open
