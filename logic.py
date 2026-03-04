def eventually(predicate):
    return f"◇({predicate})"

def always(predicate):
    return f"□({predicate})"

def until(p, q):
    return f"({p}) U ({q})"

# Goal satisfaction check for multiple goals
def goal_satisfied(goal, event):
    for g in goal:
        if g.startswith("Has(agent,"):
            obj = g.split(",")[1].strip(" )")
            found = any(
                obj == o["objectType"] and o["isPickedUp"]
                for o in event.metadata["objects"]
            )
            if not found:
                return False
        if g.startswith("At(agent,"):
            loc = g.split(",")[1].strip(" )")
            agent_pos = event.metadata["agent"]["position"]
            if loc not in [str(agent_pos)]:  # simple placeholder, real map will refine
                return False
    return True
