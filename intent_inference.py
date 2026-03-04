import json
import re
from llm_client import call_llm, parse_llm_json

CONTAINER_TYPES = {"Fridge", "Cabinet", "Drawer", "Microwave", "Safe"}
FOOD_OBJECT_TYPES = {
    "Apple", "Bread", "Banana", "Tomato", "Lettuce", "Potato", "Egg", "Sandwich"
}
DRINK_OBJECT_TYPES = {"WaterBottle", "Mug", "Cup", "Bottle", "WineBottle"}

INTENT_PROMPT = """You are an intelligent assistant that infers user goals from natural language.

Analyze the user's input and extract:
1. Primary goal(s)
2. Any subgoals or constraints
3. Object preferences if mentioned
4. Location preferences if mentioned

Output ONLY valid JSON in this exact format:
{
  "goals": ["Goal1", "Goal2"],
  "constraints": ["constraint1"],
  "object_preferences": ["ObjectType1"],
  "location_preferences": ["LocationType1"],
  "multi_step": true/false
}

Available Goals:
- GetDrink: Get any beverage (water, coffee, etc.)
- GetFood: Get food items (fruit, bread, etc.)
- GetSpecificObject: Get a specific mentioned object
- PrepareFood: Cook or prepare a meal
- CleanArea: Clean objects or surfaces
- OrganizeItems: Put items in proper places
- FindSeat: Find somewhere to sit
- UseBathroom: Use bathroom facilities
- TurnOnAppliance: Turn on device (TV, lights, etc.)
- TurnOffAppliance: Turn off device
- OpenContainer: Open cabinet, fridge, drawer, etc.
- CloseContainer: Close cabinet, fridge, drawer, etc.
- RelaxOrRest: Find place to relax
- ReadOrStudy: Get reading materials and setup
- WatchTV: Setup for watching television
- MakeBed: Organize bed and pillows
- WaterPlants: Water plants or flowers
- DisposeTrash: Throw away garbage
- SetTable: Arrange dining table
- ClearTable: Clear dishes from table

Examples:
Input: "I'm thirsty"
Output: {"goals": ["GetDrink"], "constraints": [], "object_preferences": [], "location_preferences": [], "multi_step": false}

Input: "I'm hungry, can you get me an apple from the fridge?"
Output: {"goals": ["GetFood"], "constraints": ["from_fridge"], "object_preferences": ["Apple"], "location_preferences": ["Fridge"], "multi_step": false}

Input: "I want to make a sandwich"
Output: {"goals": ["PrepareFood"], "constraints": ["sandwich"], "object_preferences": ["Bread", "Lettuce", "Tomato", "Knife"], "location_preferences": ["Kitchen"], "multi_step": true}

Input: "Turn on the TV and get me the remote"
Output: {"goals": ["TurnOnAppliance", "GetSpecificObject"], "constraints": [], "object_preferences": ["Television", "RemoteControl"], "location_preferences": [], "multi_step": true}

Input: "I need to clean up the kitchen"
Output: {"goals": ["CleanArea", "OrganizeItems"], "constraints": ["kitchen"], "object_preferences": [], "location_preferences": ["Kitchen"], "multi_step": true}

Input: "Put the dirty dishes in the sink and wipe the counter"
Output: {"goals": ["OrganizeItems", "CleanArea"], "constraints": ["dishes_to_sink", "wipe_counter"], "object_preferences": ["Plate", "Bowl", "DishSponge"], "location_preferences": ["Sink", "CounterTop"], "multi_step": true}

Input: "I'm tired and want to read a book in bed"
Output: {"goals": ["RelaxOrRest", "ReadOrStudy"], "constraints": ["in_bed"], "object_preferences": ["Book", "Bed"], "location_preferences": ["Bedroom"], "multi_step": true}

User input: """

def infer_goal(user_input, held_object=None):
    """
    Infer goal(s) from user input with support for multiple goals
    
    Returns:
        dict: Contains goals, constraints, preferences, and multi_step flag
    """
    try:
        response = call_llm(
            system_prompt=(
                "You are a goal inference expert. Extract user intentions accurately. Output only valid JSON."
            ),
            user_prompt=INTENT_PROMPT + "\n" + user_input,
            temperature=0.0
        )
        
        # Parse the response
        result = parse_llm_json(response)
        
        # Validate structure
        if "goals" not in result:
            result["goals"] = ["GetSpecificObject"]
        if "constraints" not in result:
            result["constraints"] = []
        if "object_preferences" not in result:
            result["object_preferences"] = []
        if "location_preferences" not in result:
            result["location_preferences"] = []
        if "multi_step" not in result:
            result["multi_step"] = len(result["goals"]) > 1

        return _postprocess_goal_slots(result, user_input, held_object=held_object)
        
    except json.JSONDecodeError as e:
        print(f"Failed to parse LLM response: {e}")
        # Fallback to simple goal
        return {
            "goals": ["GetSpecificObject"],
            "constraints": [],
            "object_preferences": [],
            "location_preferences": [],
            "multi_step": False
        }
    except Exception as e:
        print(f"Error in goal inference: {e}")
        return {
            "goals": ["GetSpecificObject"],
            "constraints": [],
            "object_preferences": [],
            "location_preferences": [],
            "multi_step": False
        }

def extract_objects_from_input(user_input):
    """
    Extract mentioned objects from user input using simple pattern matching
    Useful as fallback or supplement to LLM
    """
    objects = []
    # Common object keywords
    object_keywords = {
        "apple": "Apple", "bread": "Bread", "mug": "Mug", "cup": "Cup",
        "plate": "Plate", "bowl": "Bowl", "knife": "Knife", "fork": "Fork",
        "spoon": "Spoon", "book": "Book", "remote": "RemoteControl",
        "tv": "Television", "laptop": "Laptop", "phone": "CellPhone",
        "bottle": "Bottle", "water": "WaterBottle", "towel": "Towel",
        "soap": "SoapBottle", "sponge": "DishSponge", "egg": "Egg",
        "potato": "Potato", "tomato": "Tomato", "lettuce": "Lettuce",
        "pillow": "Pillow", "chair": "Chair", "light": "DeskLamp",
        "coffee machine": "CoffeeMachine", "coffeemachine": "CoffeeMachine",
    }
    
    user_lower = f" {re.sub(r'[^a-z0-9]+', ' ', user_input.lower())} "
    for keyword, obj_type in sorted(object_keywords.items(), key=lambda item: len(item[0]), reverse=True):
        normalized_keyword = f" {re.sub(r'[^a-z0-9]+', ' ', keyword.lower()).strip()} "
        if normalized_keyword in user_lower:
            objects.append(obj_type)
    
    return objects


def _postprocess_goal_slots(result: dict, user_input: str, held_object: str = None) -> dict:
    obj_prefs = list(result.get("object_preferences", []) or [])
    loc_prefs = list(result.get("location_preferences", []) or [])

    moved = [obj for obj in obj_prefs if obj in CONTAINER_TYPES]
    if moved:
        obj_prefs = [obj for obj in obj_prefs if obj not in CONTAINER_TYPES]
        for container in moved:
            if container not in loc_prefs:
                loc_prefs.append(container)

    explicit_objs = [obj for obj in extract_objects_from_input(user_input) if obj not in CONTAINER_TYPES]
    if explicit_objs:
        merged = []
        for obj in explicit_objs + obj_prefs:
            if obj not in merged:
                merged.append(obj)
        obj_prefs = merged

    user_lower = (user_input or "").lower()
    refers_to_held = any(
        token in user_lower for token in (
            " it ", " this ", " that ", " the item ", " the object ", " what you're holding",
            " what you are holding", " in your hand", " in hand"
        )
    ) or user_lower.startswith(("it ", "this ", "that "))
    if held_object and refers_to_held and held_object not in obj_prefs:
        obj_prefs = [held_object] + obj_prefs

    goals = list(result.get("goals", []) or [])
    constraints = list(result.get("constraints", []) or [])

    if "coffee" in user_lower and any(token in user_lower for token in ("make", "brew", "prepare")):
        goals = ["PrepareFood" if goal in {"GetSpecificObject", "GetDrink"} else goal for goal in goals] or ["PrepareFood"]
        if "PrepareFood" not in goals:
            goals = ["PrepareFood"] + goals
        if "coffee" not in constraints:
            constraints.append("coffee")
        coffee_objs = ["CoffeeMachine", "Mug"]
        merged = []
        for obj in coffee_objs + obj_prefs:
            if obj not in merged:
                merged.append(obj)
        obj_prefs = merged
        if "Kitchen" not in loc_prefs:
            loc_prefs.append("Kitchen")

    slice_verbs = ("slice", "cut", "chop")
    if any(token in user_lower for token in slice_verbs):
        goals = ["PrepareFood" if goal in {"GetSpecificObject", "GetFood"} else goal for goal in goals] or ["PrepareFood"]
        if "PrepareFood" not in goals:
            goals = ["PrepareFood"] + goals
        if "slice" not in constraints:
            constraints.append("slice")

        slice_targets = []
        for obj in explicit_objs + obj_prefs:
            if obj in FOOD_OBJECT_TYPES and obj not in slice_targets:
                slice_targets.append(obj)
        if held_object and held_object in FOOD_OBJECT_TYPES and held_object not in slice_targets:
            slice_targets.insert(0, held_object)

        merged = []
        for obj in slice_targets + obj_prefs:
            if obj not in merged:
                merged.append(obj)
        obj_prefs = merged

        if "Knife" not in obj_prefs and "ButterKnife" not in obj_prefs:
            obj_prefs.append("Knife")

    if "GetSpecificObject" in goals and not obj_prefs:
        if any(obj in FOOD_OBJECT_TYPES for obj in explicit_objs) or any(
            token in user_lower for token in ("egg", "apple", "bread", "banana", "tomato", "lettuce", "potato")
        ):
            goals = ["GetFood" if goal == "GetSpecificObject" else goal for goal in goals]
        elif any(obj in DRINK_OBJECT_TYPES for obj in explicit_objs) or any(
            token in user_lower for token in ("water", "drink", "coffee", "tea", "juice", "mug", "cup", "bottle")
        ):
            goals = ["GetDrink" if goal == "GetSpecificObject" else goal for goal in goals]

    result["goals"] = goals
    result["constraints"] = constraints
    result["object_preferences"] = obj_prefs
    result["location_preferences"] = loc_prefs
    return result
