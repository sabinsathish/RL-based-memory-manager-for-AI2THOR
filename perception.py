"""
Enhanced Perception System
Uses complete metadata knowledge for comprehensive object and scene tracking
"""

from actions_config import ACTIONS, OBJECT_STATES, get_all_actions

class EnvMemory:
    """
    Enhanced environment memory that tracks ALL objects using metadata
    Not limited to visible objects - uses complete scene knowledge
    """
    def __init__(self):
        # Track all objects in scene (not just visible)
        self.all_objects = {}  # {objectType: [obj_data]}
        self.object_locations = {}  # {objectType: {location_type: [positions]}}
        self.object_states = {}  # {objectId: state_dict}
        self.receptacle_contents = {}  # {receptacle_type: [contained_objects]}
        self.agent_positions = []
        self.scene_layout = {}  # Complete scene structure
        
    def update(self, event):
        """
        Update memory with complete metadata (all objects, not just visible)
        """
        self.agent_positions.append(event.metadata["agent"]["position"])
        
        # Reset per-update tracking
        self.all_objects = {}
        self.object_locations = {}
        self.object_states = {}
        self.receptacle_contents = {}
        
        # Process ALL objects from metadata
        for obj in event.metadata["objects"]:
            obj_type = obj["objectType"]
            obj_id = obj["objectId"]
            
            # Track all objects (visible and non-visible)
            if obj_type not in self.all_objects:
                self.all_objects[obj_type] = []
            self.all_objects[obj_type].append(obj)
            
            # Track complete object state
            self.object_states[obj_id] = {
                "objectType": obj_type,
                "position": obj["position"],
                "rotation": obj["rotation"],
                "visible": obj.get("visible", False),
                "isPickedUp": obj.get("isPickedUp", False),
                "pickupable": obj.get("pickupable", False),
                "receptacle": obj.get("receptacle", False),
                "openable": obj.get("openable", False),
                "isOpen": obj.get("isOpen", False),
                "toggleable": obj.get("toggleable", False),
                "isToggled": obj.get("isToggled", False),
                "isBroken": obj.get("isBroken", False),
                "isCooked": obj.get("isCooked", False),
                "isDirty": obj.get("isDirty", False),
                "isSliced": obj.get("isSliced", False),
                "isFilled": obj.get("isFilled", False),
                "canFillWithLiquid": obj.get("canFillWithLiquid", False),
                "breakable": obj.get("breakable", False),
                "sliceable": obj.get("sliceable", False),
                "cookable": obj.get("cookable", False),
                "dirtyable": obj.get("dirtyable", False),
                "canBeUsedUp": obj.get("canBeUsedUp", False),
                "parentReceptacles": obj.get("parentReceptacles", []),
                "distance": obj.get("distance", None),
                "mass": obj.get("mass", None),
                "temperature": obj.get("temperature", None),
            }
            
            # Track object locations (which receptacles contain which objects)
            parent_receptacles = obj.get("parentReceptacles", [])
            if parent_receptacles:
                # Object is inside container(s)
                for parent_id in parent_receptacles:
                    parent_obj = self._find_object_by_id(event.metadata["objects"], parent_id)
                    if parent_obj:
                        parent_type = parent_obj["objectType"]
                        if parent_type not in self.receptacle_contents:
                            self.receptacle_contents[parent_type] = []
                        self.receptacle_contents[parent_type].append(obj_type)
                
                # Track location types
                if obj_type not in self.object_locations:
                    self.object_locations[obj_type] = {}
                
                for parent_id in parent_receptacles:
                    parent_obj = self._find_object_by_id(event.metadata["objects"], parent_id)
                    if parent_obj:
                        parent_type = parent_obj["objectType"]
                        if parent_type not in self.object_locations[obj_type]:
                            self.object_locations[obj_type][parent_type] = []
                        self.object_locations[obj_type][parent_type].append(obj["position"])
            else:
                # Object is in open space
                if obj_type not in self.object_locations:
                    self.object_locations[obj_type] = {}
                if "open_space" not in self.object_locations[obj_type]:
                    self.object_locations[obj_type]["open_space"] = []
                self.object_locations[obj_type]["open_space"].append(obj["position"])
    
    def _find_object_by_id(self, objects, obj_id):
        """Find object in list by ID"""
        for obj in objects:
            if obj["objectId"] == obj_id:
                return obj
        return None
    
    def get_all_object_types(self):
        """Get all object types in scene (not just visible)"""
        return set(self.all_objects.keys())
    
    def get_object_location(self, obj_type):
        """
        Get location information for an object type
        Returns dict with location types and positions
        """
        return self.object_locations.get(obj_type, {})
    
    def get_objects_in_receptacle(self, receptacle_type):
        """Get all objects inside a receptacle"""
        return self.receptacle_contents.get(receptacle_type, [])
    
    def get_object_state(self, obj_type):
        """
        Get state of first instance of object type
        Returns complete state information
        """
        if obj_type in self.all_objects and self.all_objects[obj_type]:
            obj = self.all_objects[obj_type][0]
            return self.object_states.get(obj["objectId"])
        return None
    
    def is_object_in_container(self, obj_type, container_type):
        """Check if object is inside a specific container"""
        objects_in_container = self.receptacle_contents.get(container_type, [])
        return obj_type in objects_in_container
    
    def get_container_state(self, container_type):
        """Get open/closed state of a container"""
        state = self.get_object_state(container_type)
        if state:
            return {
                "exists": True,
                "openable": state.get("openable", False),
                "isOpen": state.get("isOpen", False),
                "contents": self.receptacle_contents.get(container_type, [])
            }
        return {"exists": False}


def all_objects(event):
    """
    Get ALL object types in scene from metadata (not just visible)
    This gives complete scene knowledge
    """
    return {obj["objectType"] for obj in event.metadata["objects"]}


def visible_objects(event):
    """Get currently visible object types"""
    return {obj["objectType"] for obj in event.metadata["objects"] if obj["visible"]}


def get_object_by_type(event, obj_type):
    """
    Get first object of given type (regardless of visibility)
    Uses complete metadata knowledge
    """
    for obj in event.metadata["objects"]:
        if obj["objectType"] == obj_type:
            return obj
    return None


def get_all_objects_by_type(event, obj_type):
    """Get all instances of an object type"""
    return [obj for obj in event.metadata["objects"] if obj["objectType"] == obj_type]


def get_object_location_info(event, obj_type):
    """
    Get comprehensive location information for an object
    Returns location, parent receptacles, and accessibility info
    """
    obj = get_object_by_type(event, obj_type)
    if not obj:
        return None
    
    return {
        "position": obj["position"],
        "visible": obj.get("visible", False),
        "parent_receptacles": obj.get("parentReceptacles", []),
        "in_container": len(obj.get("parentReceptacles", [])) > 0,
        "pickupable": obj.get("pickupable", False),
        "isPickedUp": obj.get("isPickedUp", False),
    }


def get_objects_in_receptacle(event, receptacle_type):
    """
    Find all objects inside a specific receptacle type
    Uses parent receptacle metadata
    """
    receptacle = get_object_by_type(event, receptacle_type)
    if not receptacle:
        return []
    
    receptacle_id = receptacle["objectId"]
    contained_objects = []
    
    for obj in event.metadata["objects"]:
        if receptacle_id in obj.get("parentReceptacles", []):
            contained_objects.append(obj["objectType"])
    
    return contained_objects


def reachable(event, name):
    """Check if object is within reach distance"""
    obj = get_object_by_type(event, name)
    if obj:
        return obj.get("distance", float('inf')) < 1.5
    return False


def get_object_id(event, name):
    """Get object ID for first instance of object type"""
    obj = get_object_by_type(event, name)
    return obj["objectId"] if obj else None


def get_all_object_ids(event, name):
    """Get all object IDs for a given object type"""
    return [obj["objectId"] for obj in event.metadata["objects"] if obj["objectType"] == name]


def get_object_state(event, obj_type):
    """
    Get complete state information for an object
    Returns dict with all state properties
    """
    obj = get_object_by_type(event, obj_type)
    if not obj:
        return None
    
    return {
        "objectType": obj["objectType"],
        "objectId": obj["objectId"],
        "position": obj["position"],
        "rotation": obj["rotation"],
        "visible": obj.get("visible", False),
        "distance": obj.get("distance", None),
        "pickupable": obj.get("pickupable", False),
        "isPickedUp": obj.get("isPickedUp", False),
        "receptacle": obj.get("receptacle", False),
        "openable": obj.get("openable", False),
        "isOpen": obj.get("isOpen", False),
        "toggleable": obj.get("toggleable", False),
        "isToggled": obj.get("isToggled", False),
        "isBroken": obj.get("isBroken", False),
        "isCooked": obj.get("isCooked", False),
        "isDirty": obj.get("isDirty", False),
        "isSliced": obj.get("isSliced", False),
        "isFilled": obj.get("isFilled", False),
        "canFillWithLiquid": obj.get("canFillWithLiquid", False),
        "parentReceptacles": obj.get("parentReceptacles", []),
        "mass": obj.get("mass", None),
        "temperature": obj.get("temperature", None),
    }


def find_object_path(event, obj_type):
    """
    Find the access path to an object
    Returns containers that need to be opened
    """
    obj = get_object_by_type(event, obj_type)
    if not obj:
        return None
    
    parent_ids = obj.get("parentReceptacles", [])
    containers_to_open = []
    
    for parent_id in parent_ids:
        for potential_parent in event.metadata["objects"]:
            if potential_parent["objectId"] == parent_id:
                if potential_parent.get("openable") and not potential_parent.get("isOpen"):
                    containers_to_open.append(potential_parent["objectType"])
    
    return {
        "object": obj_type,
        "accessible": True,
        "containers_to_open": containers_to_open,
        "in_container": len(parent_ids) > 0
    }


def get_scene_summary(event):
    """
    Get complete scene summary from metadata
    Returns comprehensive overview of all objects and states
    """
    all_obj_types = all_objects(event)
    visible_obj_types = visible_objects(event)
    
    # Count objects by type
    object_counts = {}
    for obj in event.metadata["objects"]:
        obj_type = obj["objectType"]
        object_counts[obj_type] = object_counts.get(obj_type, 0) + 1
    
    # Find all receptacles and their contents
    receptacles = {}
    for obj in event.metadata["objects"]:
        if obj.get("receptacle"):
            receptacle_id = obj["objectId"]
            receptacle_type = obj["objectType"]
            contents = []
            
            for other_obj in event.metadata["objects"]:
                if receptacle_id in other_obj.get("parentReceptacles", []):
                    contents.append(other_obj["objectType"])
            
            if receptacle_type not in receptacles:
                receptacles[receptacle_type] = []
            receptacles[receptacle_type].append({
                "isOpen": obj.get("isOpen", False),
                "contents": contents
            })
    
    return {
        "total_objects": len(event.metadata["objects"]),
        "unique_types": len(all_obj_types),
        "visible_types": len(visible_obj_types),
        "object_counts": object_counts,
        "receptacles": receptacles,
        "available_actions": get_all_actions(),
        "action_categories": ACTIONS,
        "tracked_object_states": OBJECT_STATES,
        "agent_position": event.metadata["agent"]["position"],
        "agent_rotation": event.metadata["agent"]["rotation"],
    }


def get_action_capabilities(event):
    """
    Return action capability summary for planning/execution introspection.
    """
    objects = event.metadata.get("objects", [])
    capability_counts = {
        "openable": 0,
        "toggleable": 0,
        "pickupable": 0,
        "sliceable": 0,
        "breakable": 0,
        "canFillWithLiquid": 0,
    }
    for obj in objects:
        for key in capability_counts:
            if obj.get(key, False):
                capability_counts[key] += 1

    return {
        "available_actions": get_all_actions(),
        "action_categories": ACTIONS,
        "tracked_object_states": OBJECT_STATES,
        "capability_counts": capability_counts,
    }
