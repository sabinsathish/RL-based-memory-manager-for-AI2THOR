"""
AI2-THOR Scene Definitions
All available scenes across different room types
"""

# All AI2-THOR scenes organized by type
SCENES = {
    "kitchen": [
        "FloorPlan1", "FloorPlan2", "FloorPlan3", "FloorPlan4", "FloorPlan5",
        "FloorPlan6", "FloorPlan7", "FloorPlan8", "FloorPlan9", "FloorPlan10",
        "FloorPlan11", "FloorPlan12", "FloorPlan13", "FloorPlan14", "FloorPlan15",
        "FloorPlan16", "FloorPlan17", "FloorPlan18", "FloorPlan19", "FloorPlan20",
        "FloorPlan21", "FloorPlan22", "FloorPlan23", "FloorPlan24", "FloorPlan25",
        "FloorPlan26", "FloorPlan27", "FloorPlan28", "FloorPlan29", "FloorPlan30",
    ],
    
    "living_room": [
        "FloorPlan201", "FloorPlan202", "FloorPlan203", "FloorPlan204", "FloorPlan205",
        "FloorPlan206", "FloorPlan207", "FloorPlan208", "FloorPlan209", "FloorPlan210",
        "FloorPlan211", "FloorPlan212", "FloorPlan213", "FloorPlan214", "FloorPlan215",
        "FloorPlan216", "FloorPlan217", "FloorPlan218", "FloorPlan219", "FloorPlan220",
        "FloorPlan221", "FloorPlan222", "FloorPlan223", "FloorPlan224", "FloorPlan225",
        "FloorPlan226", "FloorPlan227", "FloorPlan228", "FloorPlan229", "FloorPlan230",
    ],
    
    "bedroom": [
        "FloorPlan301", "FloorPlan302", "FloorPlan303", "FloorPlan304", "FloorPlan305",
        "FloorPlan306", "FloorPlan307", "FloorPlan308", "FloorPlan309", "FloorPlan310",
        "FloorPlan311", "FloorPlan312", "FloorPlan313", "FloorPlan314", "FloorPlan315",
        "FloorPlan316", "FloorPlan317", "FloorPlan318", "FloorPlan319", "FloorPlan320",
        "FloorPlan321", "FloorPlan322", "FloorPlan323", "FloorPlan324", "FloorPlan325",
        "FloorPlan326", "FloorPlan327", "FloorPlan328", "FloorPlan329", "FloorPlan330",
    ],
    
    "bathroom": [
        "FloorPlan401", "FloorPlan402", "FloorPlan403", "FloorPlan404", "FloorPlan405",
        "FloorPlan406", "FloorPlan407", "FloorPlan408", "FloorPlan409", "FloorPlan410",
        "FloorPlan411", "FloorPlan412", "FloorPlan413", "FloorPlan414", "FloorPlan415",
        "FloorPlan416", "FloorPlan417", "FloorPlan418", "FloorPlan419", "FloorPlan420",
        "FloorPlan421", "FloorPlan422", "FloorPlan423", "FloorPlan424", "FloorPlan425",
        "FloorPlan426", "FloorPlan427", "FloorPlan428", "FloorPlan429", "FloorPlan430",
    ],
    
    # RoboTHOR scenes (if available)
    "robothor": [
        f"FloorPlan_Train{i}_{j}" for i in range(1, 13) for j in range(1, 6)
    ] + [
        f"FloorPlan_Val{i}_{j}" for i in range(1, 4) for j in range(1, 6)
    ],
}

# Room-specific object expectations
ROOM_OBJECTS = {
    "kitchen": [
        "Apple", "Bread", "Tomato", "Lettuce", "Potato", "Egg", "Knife", "Fork",
        "Spoon", "Plate", "Bowl", "Cup", "Mug", "Pot", "Pan", "Microwave",
        "Toaster", "CoffeeMachine", "Fridge", "StoveBurner", "Sink", "Cabinet",
        "CounterTop", "DiningTable", "Chair", "GarbageCan", "SoapBottle",
        "DishSponge", "Faucet", "Bottle", "WineBottle",
    ],
    
    "living_room": [
        "Television", "RemoteControl", "Sofa", "ArmChair", "CoffeeTable",
        "Painting", "FloorLamp", "DeskLamp", "Newspaper", "Book", "Laptop",
        "Pillow", "Curtains", "Blinds", "Vase", "Statue", "LightSwitch",
        "SideTable", "Box", "Footstool", "Ottoman", "Candle",
    ],
    
    "bedroom": [
        "Bed", "Pillow", "Book", "AlarmClock", "CellPhone", "Laptop", "Pencil",
        "Pen", "Mirror", "Dresser", "Drawer", "Desk", "DeskLamp", "Chair",
        "Cloth", "CD", "CreditCard", "KeyChain", "BaseballBat", "Basketball",
        "TennisRacket", "Painting", "LightSwitch", "Blinds",
    ],
    
    "bathroom": [
        "Toilet", "ToiletPaper", "Towel", "HandTowel", "SoapBar", "SoapBottle",
        "ShowerDoor", "ShowerCurtain", "Bathtub", "Sink", "Mirror", "Plunger",
        "SprayBottle", "ScrubBrush", "ShowerHead", "Faucet", "Cabinet",
        "LightSwitch", "TowelHolder", "HandTowelHolder", "ToiletPaperHanger",
    ],
}

# Typical locations for objects within rooms
OBJECT_LOCATIONS = {
    "Apple": ["CounterTop", "Fridge", "DiningTable", "Sink", "Bowl"],
    "Bread": ["CounterTop", "Fridge", "DiningTable", "Toaster"],
    "Mug": ["CounterTop", "CoffeeMachine", "Sink", "Cabinet", "DiningTable"],
    "Plate": ["CounterTop", "Sink", "Cabinet", "DiningTable", "Dresser"],
    "Knife": ["CounterTop", "Sink", "Drawer", "DiningTable"],
    "Book": ["Desk", "Shelf", "Bed", "Sofa", "CoffeeTable"],
    "Laptop": ["Desk", "Bed", "CoffeeTable", "CounterTop"],
    "RemoteControl": ["Sofa", "CoffeeTable", "Bed", "ArmChair"],
    "ToiletPaper": ["ToiletPaperHanger", "Cabinet", "Toilet", "CounterTop"],
    "Towel": ["TowelHolder", "Bathtub", "Sink", "Cabinet"],
}

def get_all_scenes():
    """Get flattened list of all scenes"""
    all_scenes = []
    for scenes in SCENES.values():
        all_scenes.extend(scenes)
    return all_scenes

def get_scene_type(scene_name):
    """Determine room type from scene name"""
    if scene_name.startswith("FloorPlan") and not scene_name[9].isalpha():
        num = int(scene_name.replace("FloorPlan", "").split("_")[0])
        if 1 <= num <= 30:
            return "kitchen"
        elif 201 <= num <= 230:
            return "living_room"
        elif 301 <= num <= 330:
            return "bedroom"
        elif 401 <= num <= 430:
            return "bathroom"
    return "robothor"

def get_expected_objects(scene_name):
    """Get expected objects for a scene"""
    scene_type = get_scene_type(scene_name)
    return ROOM_OBJECTS.get(scene_type, [])

def get_likely_locations(object_type):
    """Get likely receptacles for an object"""
    return OBJECT_LOCATIONS.get(object_type, [])
