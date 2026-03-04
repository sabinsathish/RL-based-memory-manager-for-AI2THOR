from perception import visible_objects, reachable, get_object_id, EnvMemory
from logic import goal_satisfied

class PlannerExecutor:
    def __init__(self, controller):
        self.controller = controller
        self.memory = EnvMemory()

    def plan_step(self, goals):
        event = self.controller.last_event
        self.memory.update(event)

        if goal_satisfied(goals, event):
            return False

        # Iterate over goals and act on first unsatisfied
        for g in goals:
            if g.startswith("Has(agent,"):
                obj = g.split(",")[1].strip(" )")
                if obj not in visible_objects(event):
                    self.controller.step(action="RotateRight", degrees=90)
                    return True
                elif not reachable(event, obj):
                    self.controller.step(action="MoveAhead")
                    return True
                else:
                    obj_id = get_object_id(event, obj)
                    self.controller.step(action="PickupObject", objectId=obj_id)
                    return True

            if g.startswith("At(agent,"):
                # Move agent to target location (simplified, uses memory)
                self.controller.step(action="MoveAhead")  # placeholder
                return True
        return True
