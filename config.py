"""
Configuration File for AI2-THOR Memory-Enhanced Agent
Centralized settings for LLM, memory, and agent parameters
"""

import os

# ============================================================================
# LLM CONFIGURATION
# ============================================================================

# GPT-OSS-120B Server Configuration
LLM_CONFIG = {
    # Prefer environment variables so you can switch droplets without editing code
    "url": os.getenv("LLM_URL", "http://134.199.203.175:8000/v1/chat/completions"),
    "model": os.getenv("LLM_MODEL", "openai/gpt-oss-120b"),
    # Leave empty if your server does not require auth
    "api_token": os.getenv("LLM_API_TOKEN", "GGimQV2tUrculnHvUnt7KnLg5W3nm6OhqF5+NZLs9a2TvmyPG"),
    "timeout": int(os.getenv("LLM_TIMEOUT", "60")),
    "default_temperature": float(os.getenv("LLM_TEMPERATURE", "0.1")),
    "max_retries": int(os.getenv("LLM_MAX_RETRIES", "3"))
}

# ============================================================================
# MEMORY CONFIGURATION
# ============================================================================

# Memory Storage Paths
MEMORY_CONFIG = {
    "base_dir": "memory",
    "episodic_db": "episodic.db",
    "semantic_json": "semantic.json",
    "embeddings_file": "embeddings.faiss"  # For future enhancement
}

# Episodic Memory Settings
EPISODIC_CONFIG = {
    "max_episodes": 1000,              # Maximum number of episodes to keep
    "importance_threshold": 0.1,       # Minimum importance to retain
    "auto_forget_interval": 100,       # Forget every N tasks
    "similarity_threshold": 0.7,       # For episode merging
}

# Forgetting Algorithm Settings
FORGETTING_CONFIG = {
    "decay_rate": 0.1,                 # λ in exponential decay (higher = faster forgetting)
    "time_unit": 86400.0,              # Time unit in seconds (86400 = 1 day)
    "min_frequency_boost": 1.0,        # Minimum frequency multiplier
    "pattern_compression_threshold": 3  # Min episodes to create pattern
}

# Importance Calculation Weights
IMPORTANCE_WEIGHTS = {
    "success_score": 0.4,              # Weight for task success rate
    "object_rarity": 0.3,              # Weight for rare object usage
    "complexity": 0.2,                 # Weight for task complexity
    "baseline": 0.1                    # Baseline importance
}

# ============================================================================
# AI2-THOR CONFIGURATION
# ============================================================================

# Default Scene Settings
THOR_CONFIG = {
    "default_scene": "FloorPlan1",
    "grid_size": 0.25,
    "render_depth": False,
    "render_segmentation": False,
    "window_width": 300,
    "window_height": 300,
    "field_of_view": 90
}

# Navigation Settings
NAVIGATION_CONFIG = {
    "rotation_degrees": 45,            # Default rotation angle
    "movement_step": 0.25,             # Grid size for movement
    "max_search_rotations": 8,         # Max rotations when searching for objects
    "proximity_threshold": 1.5         # Distance to consider object "close"
}

# ============================================================================
# PLANNING CONFIGURATION
# ============================================================================

# Smart Planner Settings
SMART_PLANNER_CONFIG = {
    "use_metadata": True,              # Use metadata for planning
    "max_plan_length": 10,             # Max actions in plan
    "temperature": 0.0,                # Deterministic planning
    "fallback_to_simple": True         # Use simple planner if smart fails
}

# Goal Inference Settings
GOAL_INFERENCE_CONFIG = {
    "confidence_threshold": 0.6,       # Minimum confidence for goal selection
    "max_goals": 3,                    # Max goals to infer
    "use_context": True                # Use scene context
}

# ============================================================================
# EXECUTION CONFIGURATION
# ============================================================================

# Action Execution Settings
EXECUTION_CONFIG = {
    "max_retries": 3,                  # Retries per action
    "action_timeout": 10,              # Timeout per action
    "verify_success": True             # Verify action success
}

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def get_llm_url():
    """Get current LLM URL"""
    return LLM_CONFIG["url"]

def get_llm_model():
    """Get current LLM model name"""
    return LLM_CONFIG["model"]

def get_memory_base_dir():
    """Get memory storage directory"""
    return MEMORY_CONFIG["base_dir"]

def update_llm_ip(new_ip: str, port: int = 8000):
    """Update LLM server IP address"""
    LLM_CONFIG["url"] = f"http://{new_ip}:{port}/v1/chat/completions"
    print(f"✅ Updated LLM URL to: {LLM_CONFIG['url']}")

def print_config_summary():
    """Print current configuration summary"""
    print("\n📋 Configuration Summary:")
    print("=" * 50)
    print("LLM Settings:")
    print(f"  URL: {LLM_CONFIG['url']}")
    print(f"  Model: {LLM_CONFIG['model']}")
    print(f"  Timeout: {LLM_CONFIG['timeout']}s")
    print(f"  Temperature: {LLM_CONFIG['default_temperature']}")
    print(f"  Max Retries: {LLM_CONFIG['max_retries']}")
    
    print("\nMemory Settings:")
    print(f"  Base Directory: {MEMORY_CONFIG['base_dir']}")
    print(f"  Max Episodes: {EPISODIC_CONFIG['max_episodes']}")
    print(f"  Auto-forget Interval: {EPISODIC_CONFIG['auto_forget_interval']}")
    
    print("\nTHOR Settings:")
    print(f"  Default Scene: {THOR_CONFIG['default_scene']}")
    print(f"  Grid Size: {THOR_CONFIG['grid_size']}")
    print("=" * 50)

def validate_config():
    """Validate configuration settings"""
    errors = []
    
    # Validate LLM URL
    if not LLM_CONFIG["url"].startswith("http"):
        errors.append("LLM URL must start with http:// or https://")
    
    # Validate timeout
    if LLM_CONFIG["timeout"] <= 0:
        errors.append("LLM timeout must be positive")
    
    # Validate temperature
    if not 0.0 <= LLM_CONFIG["default_temperature"] <= 1.0:
        errors.append("LLM temperature must be between 0.0 and 1.0")
    
    # Validate memory settings
    if EPISODIC_CONFIG["max_episodes"] <= 0:
        errors.append("Max episodes must be positive")
    
    if EPISODIC_CONFIG["importance_threshold"] < 0:
        errors.append("Importance threshold cannot be negative")
    
    if errors:
        print("❌ Configuration Errors:")
        for error in errors:
            print(f"  - {error}")
        return False
    
    print("✅ Configuration validated successfully")
    return True

if __name__ == "__main__":
    print_config_summary()
    validate_config()
