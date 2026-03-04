"""
Comprehensive AI2-THOR Action Definitions
Includes all available actions with parameters and preconditions
"""

# All available AI2-THOR actions categorized
ACTIONS = {
    # Navigation Actions
    "navigation": [
        "MoveAhead",
        "MoveBack", 
        "MoveLeft",
        "MoveRight",
        "RotateLeft",
        "RotateRight",
        "LookUp",
        "LookDown",
        "Teleport",
        "TeleportFull",
        "Crouch",
        "Stand",
    ],
    
    # Object Interaction Actions
    "interaction": [
        "PickupObject",
        "PutObject",
        "DropHandObject",
        "ThrowObject",
        "PushObject",
        "PullObject",
        "OpenObject",
        "CloseObject",
        "BreakObject",
        "SliceObject",
        "ToggleObjectOn",
        "ToggleObjectOff",
        "UseUpObject",
        "DirtyObject",
        "CleanObject",
        "FillObjectWithLiquid",
        "EmptyLiquidFromObject",
        "CookObject",
    ],
    
    # Advanced Manipulation
    "advanced": [
        "RotateHand",
        "MoveHandAhead",
        "MoveHandBack",
        "MoveHandUp",
        "MoveHandDown",
        "MoveHandLeft",
        "MoveHandRight",
        "RotateHandByDegrees",
    ],
    
    # Vision and Perception
    "perception": [
        "GetReachablePositions",
        "GetSpawnCoordinatesAboveReceptacle",
        "VisualizeReachablePositions",
        "VisualizeOccludedPositions",
        "VisualizePath",
    ],
    
    # Scene Manipulation
    "scene": [
        "RandomInitialize",
        "SetObjectStates",
        "CreateObject",
        "RemoveObject",
        "SetObjectPoses",
        "SetRoomTemperature",
    ],
}

# Object state properties
OBJECT_STATES = [
    "isOpen",
    "isToggled",
    "isBroken",
    "isCooked",
    "isDirty",
    "isSliced",
    "isFilled",
    "isPickedUp",
    "temperature",
    "mass",
]

# Common receptacles
RECEPTACLES = [
    "CounterTop",
    "Cabinet",
    "Drawer",
    "Fridge",
    "Microwave",
    "Sink",
    "SinkBasin",
    "Table",
    "DiningTable",
    "CoffeeTable",
    "Desk",
    "Shelf",
    "Dresser",
    "Bed",
    "Sofa",
    "ArmChair",
    "GarbageCan",
    "Bowl",
    "Pot",
    "Pan",
    "Mug",
    "Plate",
    "Box",
    "Safe",
    "Bathtub",
    "BathtubBasin",
    "ToiletPaperHanger",
    "TowelHolder",
    "HandTowelHolder",
]

# All object types in AI2-THOR
OBJECT_TYPES = [
    # Kitchen Objects
    "Apple", "Bread", "Tomato", "Lettuce", "Potato", "Egg", "ButterKnife",
    "Fork", "Spoon", "Knife", "Plate", "Bowl", "Cup", "Mug", "Pot", "Pan",
    "Kettle", "Microwave", "Toaster", "CoffeeMachine", "Fridge", "StoveBurner",
    "DishSponge", "SoapBottle", "Spatula", "Ladle", "WineBottle", "Bottle",
    "SaltShaker", "PepperShaker", "PaperTowelRoll", "Faucet",
    
    # Bedroom Objects
    "Bed", "Pillow", "Book", "AlarmClock", "CellPhone", "KeyChain", "Pencil",
    "Pen", "CreditCard", "BaseballBat", "Basketball", "TennisRacket", "Cloth",
    "CD", "Laptop", "Mirror", "Dresser", "Drawer", "Desk", "DeskLamp",
    
    # Bathroom Objects
    "Toilet", "ToiletPaper", "ToiletPaperHanger", "Towel", "TowelHolder",
    "HandTowel", "HandTowelHolder", "SoapBar", "SoapBottle", "ShowerDoor",
    "ShowerCurtain", "Bathtub", "BathtubBasin", "Sink", "SinkBasin", "Plunger",
    "SprayBottle", "ScrubBrush", "ShowerHead", "Faucet",
    
    # Living Room Objects
    "Television", "RemoteControl", "Painting", "FloorLamp", "DeskLamp",
    "Newspaper", "Statue", "LightSwitch", "Candle", "Vase", "Watch",
    "WateringCan", "Box", "Footstool", "Ottoman", "ArmChair", "Sofa",
    "CoffeeTable", "SideTable", "Pillow", "Curtains", "Blinds",
    
    # General Household
    "GarbageCan", "Safe", "Chair", "Stool", "Window", "Cabinet", "Shelf",
    "CounterTop", "DiningTable", "TissueBox", "Boots", "Dumbbell", "BaseballBat",
    "TeddyBear", "TennisRacket", "Poster", "Cloth", "Candle",
]

# Action preconditions and effects
ACTION_REQUIREMENTS = {
    "PickupObject": {
        "requires": ["visible", "pickupable", "hands_empty"],
        "effects": ["in_inventory"],
    },
    "PutObject": {
        "requires": ["holding_object", "receptacle_visible", "receptacle_accessible"],
        "effects": ["hands_empty", "object_in_receptacle"],
    },
    "OpenObject": {
        "requires": ["visible", "openable", "not_open"],
        "effects": ["is_open"],
    },
    "CloseObject": {
        "requires": ["visible", "openable", "is_open"],
        "effects": ["not_open"],
    },
    "ToggleObjectOn": {
        "requires": ["visible", "toggleable", "not_toggled"],
        "effects": ["is_toggled"],
    },
    "ToggleObjectOff": {
        "requires": ["visible", "toggleable", "is_toggled"],
        "effects": ["not_toggled"],
    },
    "SliceObject": {
        "requires": ["visible", "sliceable", "holding_knife"],
        "effects": ["is_sliced"],
    },
    "CookObject": {
        "requires": ["visible", "cookable", "near_heat_source"],
        "effects": ["is_cooked"],
    },
    "CleanObject": {
        "requires": ["visible", "cleanable", "is_dirty", "water_source"],
        "effects": ["not_dirty"],
    },
    "DirtyObject": {
        "requires": ["visible"],
        "effects": ["is_dirty"],
    },
    "FillObjectWithLiquid": {
        "requires": ["visible", "canFillWithLiquid", "near_water_source"],
        "effects": ["is_filled"],
    },
    "EmptyLiquidFromObject": {
        "requires": ["visible", "is_filled"],
        "effects": ["not_filled"],
    },
}

def get_all_actions():
    """Get flattened list of all actions"""
    all_actions = []
    for category in ACTIONS.values():
        all_actions.extend(category)
    return all_actions

def get_action_category(action_name):
    """Get category for a specific action"""
    for category, actions in ACTIONS.items():
        if action_name in actions:
            return category
    return None

def get_action_requirements(action_name):
    """Get requirements for a specific action"""
    return ACTION_REQUIREMENTS.get(action_name, {})
