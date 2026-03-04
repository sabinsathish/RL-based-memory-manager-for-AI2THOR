from locations_config import get_likely_locations, ROOM_OBJECTS

CONTAINER_TYPES = {"Fridge", "Cabinet", "Drawer", "Microwave", "Safe"}

def _with_indefinite_article(noun: str) -> str:
    text = (noun or "").strip()
    if not text:
        return text
    article = "an" if text[0].lower() in {"a", "e", "i", "o", "u"} else "a"
    return f"{article} {text}"

def resolve_goal(goal_data, objects_in_scene, held_object=None):
    """
    Resolve goal(s) into executable instructions based on scene context
    
    Args:
        goal_data: dict with goals, constraints, preferences from intent inference
        objects_in_scene: set of available object types
        
    Returns:
        str or list: Instruction(s) to pass to planner
    """
    goals = goal_data.get("goals", [])
    constraints = goal_data.get("constraints", [])
    obj_prefs = goal_data.get("object_preferences", [])
    loc_prefs = goal_data.get("location_preferences", [])
    multi_step = goal_data.get("multi_step", False)
    
    instructions = []
    
    for goal in goals:
        instruction = _resolve_single_goal(
            goal, objects_in_scene, constraints, obj_prefs, loc_prefs, held_object=held_object
        )
        if instruction:
            instructions.append(instruction)
    
    # Return single instruction or multiple
    if len(instructions) == 0:
        return "explore the environment"
    elif len(instructions) == 1:
        return instructions[0]
    else:
        return instructions if multi_step else instructions[0]

def _resolve_single_goal(goal, objects_in_scene, constraints, obj_prefs, loc_prefs, held_object=None):
    """Resolve a single goal to instruction"""
    sanitized_obj_prefs = [obj for obj in obj_prefs if obj not in CONTAINER_TYPES]
    retrieval_hints = [obj for obj in sanitized_obj_prefs if obj in objects_in_scene]

    def _preferred_available(candidates):
        for obj in retrieval_hints:
            if obj in candidates:
                return obj
        for obj in candidates:
            if obj in objects_in_scene:
                return obj
        return None
    
    if goal == "GetDrink":
        # Check preferences first
        for obj in retrieval_hints:
            loc_hint = _get_location_hint(obj, loc_prefs, objects_in_scene)
            return f"get me {_with_indefinite_article(obj.lower())}{loc_hint}"
        
        # Then check available drinks
        drinks = ["WaterBottle", "Mug", "Cup", "Bottle", "WineBottle"]
        for drink in drinks:
            if drink in objects_in_scene:
                loc_hint = _get_location_hint(drink, loc_prefs, objects_in_scene)
                return f"get me {_with_indefinite_article(drink.lower())}{loc_hint}"
        
        return "get me a drink"
    
    elif goal == "GetFood":
        # Check preferences
        for obj in retrieval_hints:
            loc_hint = _get_location_hint(obj, loc_prefs, objects_in_scene)
            return f"get me {_with_indefinite_article(obj.lower())}{loc_hint}"
        
        # Check available food
        foods = ["Apple", "Bread", "Banana", "Tomato", "Lettuce", "Potato", 
                 "Egg", "Sandwich"]
        for food in foods:
            if food in objects_in_scene:
                loc_hint = _get_location_hint(food, loc_prefs, objects_in_scene)
                return f"get me {_with_indefinite_article(food.lower())}{loc_hint}"
        
        return "get me some food"
    
    elif goal == "GetSpecificObject":
        # Use preferences to determine object
        for obj in retrieval_hints:
            loc_hint = _get_location_hint(obj, loc_prefs, objects_in_scene)
            return f"get me {_with_indefinite_article(obj.lower())}{loc_hint}"
        
        return "find an object"
    
    elif goal == "PrepareFood":
        # Multi-step food preparation
        if "slice" in constraints or "cut" in constraints:
            target = _preferred_available(["Apple", "Bread", "Banana", "Tomato", "Lettuce", "Potato", "Egg"])
            if target:
                return f"slice the {target.lower()} with a knife"
            return "slice the food with a knife"
        if "sandwich" in constraints:
            return "prepare a sandwich with bread, lettuce, tomato, and knife"
        elif "coffee" in constraints:
            if "CoffeeMachine" in objects_in_scene and "Mug" in objects_in_scene:
                return "make coffee using the coffee machine and mug"
            if "CoffeeMachine" in objects_in_scene:
                return "make coffee using the coffee machine"
            return "make coffee"
        else:
            appliances = ["Microwave", "Toaster", "CoffeeMachine", "StoveBurner"]
            for app in appliances:
                if app in objects_in_scene:
                    return f"prepare food using the {app.lower()}"
        
        return "prepare a meal"
    
    elif goal == "CleanArea":
        target_area = _extract_area_from_constraints(constraints)
        if target_area:
            return f"clean the {target_area}"
        
        # Default cleaning objects
        if "DishSponge" in objects_in_scene or "SoapBottle" in objects_in_scene:
            return "clean the area with sponge and soap"
        
        return "clean the area"
    
    elif goal == "OrganizeItems":
        if held_object:
            target = _get_preferred_target(loc_prefs, objects_in_scene)
            if target:
                prep = "in" if target in CONTAINER_TYPES or "Sink" in target or "Basin" in target else "on"
                return f"put the {held_object.lower()} {prep} the {target.lower()}"
            return f"put down the {held_object.lower()} in an appropriate place"
        if "dishes_to_sink" in constraints:
            return "put all plates and bowls in the sink"
        elif "clothes" in constraints:
            return "put clothes in the dresser"
        else:
            return "organize items to their proper places"
    
    elif goal == "FindSeat":
        seats = ["Chair", "Sofa", "ArmChair", "Stool", "Bed"]
        for seat in seats:
            if seat in objects_in_scene:
                return f"find and go to {_with_indefinite_article(seat.lower())}"
        
        return "find a place to sit"
    
    elif goal == "UseBathroom":
        bathroom_objects = ["Toilet", "Sink", "Shower", "Bathtub"]
        for obj in bathroom_objects:
            if obj in objects_in_scene:
                return f"use the {obj.lower()}"
        
        return "use bathroom facilities"
    
    elif goal == "TurnOnAppliance":
        for obj in obj_prefs:
            if obj in objects_in_scene:
                return f"turn on the {obj.lower()}"
        
        appliances = ["Television", "DeskLamp", "FloorLamp", "Microwave", "Toaster"]
        for app in appliances:
            if app in objects_in_scene:
                return f"turn on the {app.lower()}"
        
        return "turn on an appliance"
    
    elif goal == "TurnOffAppliance":
        for obj in obj_prefs:
            if obj in objects_in_scene:
                return f"turn off the {obj.lower()}"
        
        return "turn off an appliance"
    
    elif goal == "OpenContainer":
        containers = ["Fridge", "Cabinet", "Drawer", "Microwave", "Safe"]
        
        # Check preferences
        for loc in loc_prefs:
            if loc in containers and loc in objects_in_scene:
                return f"open the {loc.lower()}"
        
        for container in containers:
            if container in objects_in_scene:
                return f"open the {container.lower()}"
        
        return "open a container"
    
    elif goal == "CloseContainer":
        for loc in loc_prefs:
            if loc in objects_in_scene:
                return f"close the {loc.lower()}"
        
        return "close the container"
    
    elif goal == "RelaxOrRest":
        relax_objects = ["Bed", "Sofa", "ArmChair"]
        for obj in relax_objects:
            if obj in objects_in_scene:
                return f"go to the {obj.lower()} to relax"
        
        return "find a place to rest"
    
    elif goal == "ReadOrStudy":
        if "Book" in objects_in_scene:
            return "get a book and find a place to read"
        
        return "setup for reading or studying"
    
    elif goal == "WatchTV":
        if "Television" in objects_in_scene and "RemoteControl" in objects_in_scene:
            return "turn on the TV and get the remote control"
        elif "Television" in objects_in_scene:
            return "turn on the television"
        
        return "setup for watching TV"
    
    elif goal == "MakeBed":
        if "Bed" in objects_in_scene and "Pillow" in objects_in_scene:
            return "arrange the bed and pillows neatly"
        
        return "make the bed"
    
    elif goal == "WaterPlants":
        if "WateringCan" in objects_in_scene:
            return "fill the watering can and water plants"
        
        return "water the plants"
    
    elif goal == "DisposeTrash":
        if held_object:
            if "GarbageCan" in objects_in_scene:
                return f"put the {held_object.lower()} in the garbage can"
            return f"dispose of the {held_object.lower()}"
        if "GarbageCan" in objects_in_scene:
            return "put trash in the garbage can"
        
        return "dispose of trash"
    
    elif goal == "SetTable":
        return "arrange plates, forks, spoons, and knives on the dining table"
    
    elif goal == "ClearTable":
        return "collect all plates and utensils from the table and put them in the sink"
    
    return goal.lower().replace("_", " ")

def _get_location_hint(object_type, loc_prefs, objects_in_scene):
    """Generate location hint for object retrieval"""
    # Check if preferred location exists
    for loc in loc_prefs:
        if loc in objects_in_scene:
            return f" from the {loc.lower()}"
    
    # Check likely locations
    likely_locs = get_likely_locations(object_type)
    for loc in likely_locs:
        if loc in objects_in_scene:
            return f" from the {loc.lower()}"
    
    return ""

def _get_preferred_target(loc_prefs, objects_in_scene):
    for loc in loc_prefs:
        if loc in objects_in_scene:
            return loc
    return None

def _extract_area_from_constraints(constraints):
    """Extract area/room name from constraints"""
    areas = ["kitchen", "bathroom", "bedroom", "living room", "counter", "table"]
    for constraint in constraints:
        for area in areas:
            if area in constraint.lower():
                return area
    return None
