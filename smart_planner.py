"""
Smart Minimal Planner
Generates efficient plans using complete metadata knowledge.

IMPORTANT CHANGE (per your request):
- The LLM (GPT-OSS-120B) is ALWAYS used to generate the plan first.
- Rule-based patterns are kept only as a fallback if the LLM fails / returns invalid JSON.
- Planner can output navigation actions:
    - NavigateToObject(objectType)
    - NavigateToLocation(x, z)
Navigation is executed using real movement (MoveAhead/Rotate*), not teleport.
"""

import json
import re
from typing import Dict, List, Optional
from llm_client import call_llm, parse_llm_json
from metadata_analyzer import MetadataAnalyzer

SMART_PLANNER_PROMPT = """You are an expert AI2-THOR planner that creates MINIMAL, EFFICIENT action sequences.

CRITICAL RULES:
1. The agent is OMNISCIENT via metadata: it knows ALL objects and their positions even if not visible.
2. Use navigation actions when the instruction requires going somewhere OR before interacting with a far object.
3. Avoid redundant actions using metadata state (already open, already on, already holding, etc.).
4. Do NOT output Teleport. Navigation must be expressed using NavigateToObject / NavigateToLocation only.

AVAILABLE ACTIONS (OUTPUT THESE ONLY):
- NavigateToObject(objectType): Move near an object using its metadata position (works even if invisible)
- NavigateToLocation(x, z): Move near a world coordinate
- Plus any standard AI2-THOR interaction action supported by the executor when needed.

You have access to complete scene metadata including:
- All objects and their locations
- Object states (open/closed, on/off, pickupable, receptacle, etc.)
- What the agent is holding

METADATA SUMMARY:
{metadata_summary}

CURRENT INVENTORY: {inventory}

OUTPUT FORMAT (JSON ONLY):
{{
  "reasoning": "Brief explanation of plan",
  "plan": [
    {{
      "action": "ActionName",
      "objectType": "ObjectType",
      "target": "TargetType",
      "x": 0.0, "y": 0.0, "z": 0.0,
      "degrees": 45.0, "moveMagnitude": 0.25, "horizon": 0.0,
      "forceAction": false, "openness": 1.0, "direction": "Ahead", "distance": 1.0
    }}
  ]
}}

IMPORTANT:
- Output ONLY valid JSON
- Plan should be minimal (typically 1-6 steps)
- Return an empty plan [] ONLY if the exact requested goal is already satisfied by current metadata.
- Never treat unrelated object states (e.g., holding Egg) as satisfying a different target (e.g., Fridge).
"""

class SmartPlanner:
    """Smart planner using complete metadata knowledge"""

    def __init__(self, controller):
        self.controller = controller
        self.analyzer = MetadataAnalyzer(controller)
        self.supported_actions = {
            "NavigateToObject", "NavigateToLocation",
            "PickupObject", "PutObject", "DropHandObject",
            "OpenObject", "CloseObject",
            "ToggleObjectOn", "ToggleObjectOff",
            "SliceObject", "BreakObject", "DirtyObject", "CleanObject",
            "FillObjectWithLiquid", "EmptyLiquidFromObject", "UseUpObject",
            "CookObject", "PushObject", "PullObject",
        }
        self.max_autonomous_repairs = 2

        # Keep patterns as fallback only (do not remove functionality)
        self.patterns = {
            "open": [{"action": "OpenObject"}],
            "close": [{"action": "CloseObject"}],
            "pickup": [{"action": "PickupObject"}],
            "pick up": [{"action": "PickupObject"}],
            "get": [{"action": "PickupObject"}],
            "turn on": [{"action": "ToggleObjectOn"}],
            "turn off": [{"action": "ToggleObjectOff"}],
            "go to": [{"action": "NavigateToObject"}],
            "navigate to": [{"action": "NavigateToObject"}],
            "move to": [{"action": "NavigateToObject"}],
            "approach": [{"action": "NavigateToObject"}],
        }

    def generate_plan(self, instruction, memory_context: str = None):
        """
        Generate minimal plan for instruction using metadata.
        LLM is used first; fallback is used only if LLM fails.
        """
        metadata_summary = self.analyzer.analyze_scene()
        metadata_str = self._format_metadata(metadata_summary)
        inventory_str = ", ".join(metadata_summary["inventory"]) if metadata_summary["inventory"] else "empty"

        system_prompt = SMART_PLANNER_PROMPT.format(
            metadata_summary=metadata_str,
            inventory=inventory_str
        )

        user_prompt = f"Instruction: {instruction}\n"
        if memory_context:
            user_prompt += f"\nMEMORY CONTEXT (use if relevant; keep plan minimal):\n{memory_context}\n"
        user_prompt += "\nSUPPORTED ACTION NAMES:\n" + ", ".join(sorted(self.supported_actions)) + "\n"
        user_prompt += """
Create the MINIMAL plan.
If the task involves an object that may be far, include NavigateToObject(objectType) before interacting.
Output ONLY valid JSON.
"""

        # 1) Always try LLM first (your request)
        try:
            response = call_llm(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.0
            )

            plan_data = parse_llm_json(response)
            plan = plan_data.get("plan", [])
            reasoning = plan_data.get("reasoning", "")
            print(f"💡 Reasoning: {reasoning}")

            if isinstance(plan, list) and len(plan) == 0:
                # Empty plan is valid: goal already satisfied.
                return []

            validated, dropped = self._validate_plan(plan, metadata_summary, return_diagnostics=True)
            if validated:
                stabilized = self._stabilize_plan(validated, metadata_summary)
                optimized = self._optimize_plan_sequence(stabilized)
                revalidated = self._validate_plan(optimized, metadata_summary)
                return revalidated

            # Autonomous self-repair loop: ask the model to fix invalid object/action bindings.
            repaired = self._repair_plan_autonomously(
                instruction=instruction,
                original_plan=plan,
                dropped_reasons=dropped,
                metadata_summary=metadata_summary,
                memory_context=memory_context,
            )
            if repaired:
                stabilized = self._stabilize_plan(repaired, metadata_summary)
                optimized = self._optimize_plan_sequence(stabilized)
                revalidated = self._validate_plan(optimized, metadata_summary)
                return revalidated
            return validated

        except Exception as e:
            print(f"⚠️  LLM planning failed, using fallback: {e}")
            # 2) Fallback preserves previous functionality
            return self.generate_plan_without_llm(instruction)

    def generate_plan_without_llm(self, instruction):
        """Fallback planner without LLM"""
        metadata_summary = self.analyzer.analyze_scene()
        intent_plan = self._rule_based_intent_plan(instruction, metadata_summary)
        if intent_plan:
            stabilized = self._stabilize_plan(intent_plan, metadata_summary)
            optimized = self._optimize_plan_sequence(stabilized)
            return self._validate_plan(optimized, metadata_summary)
        predefined_plan = self._check_predefined_patterns(instruction, metadata_summary)
        if predefined_plan:
            return predefined_plan
        return self._fallback_plan(instruction, metadata_summary)

    # ---------------------------
    # Fallback logic (kept)
    # ---------------------------

    def _check_predefined_patterns(self, instruction, metadata_summary):
        instruction_lower = instruction.lower()
        words = instruction_lower.split()
        target_obj = None

        for word in words:
            for obj_type in metadata_summary["available_objects"]:
                if word in obj_type.lower():
                    target_obj = obj_type
                    break
            if target_obj:
                break

        for pattern, template in self.patterns.items():
            if pattern in instruction_lower and target_obj:
                action_plan = []
                for step in template:
                    step_copy = step.copy()
                    if step_copy["action"] in ("NavigateToObject", "OpenObject", "CloseObject", "PickupObject", "ToggleObjectOn", "ToggleObjectOff"):
                        step_copy["objectType"] = target_obj
                    action_plan.append(step_copy)
                return self._validate_plan(action_plan, metadata_summary)

        return None

    def _fallback_plan(self, instruction, metadata_summary):
        instruction_lower = instruction.lower()

        target_obj = None
        for obj_type in metadata_summary["available_objects"]:
            if obj_type.lower() in instruction_lower:
                target_obj = obj_type
                break

        if not target_obj:
            return []

        if instruction_lower.startswith(("go to", "navigate to", "move to", "approach")):
            return [{"action": "NavigateToObject", "objectType": target_obj}]

        if "open" in instruction_lower:
            return [{"action": "OpenObject", "objectType": target_obj}]
        if "close" in instruction_lower:
            return [{"action": "CloseObject", "objectType": target_obj}]
        if "pick" in instruction_lower or "get" in instruction_lower:
            return [{"action": "NavigateToObject", "objectType": target_obj},
                    {"action": "PickupObject", "objectType": target_obj}]
        if "turn on" in instruction_lower:
            return [{"action": "ToggleObjectOn", "objectType": target_obj}]
        if "turn off" in instruction_lower:
            return [{"action": "ToggleObjectOff", "objectType": target_obj}]

        return []

    # ---------------------------
    # Metadata formatting/validation
    # ---------------------------

    def _build_allowed_task_actions(self) -> List[str]:
        actions = []
        for category in ("navigation", "interaction"):
            actions.extend(ACTIONS.get(category, []))
        return sorted(set(actions))

    def _build_action_catalog(self) -> str:
        explicit_fields = {
            "NavigateToObject": ["objectType or objectId"],
            "NavigateToLocation": ["x", "z"],
            "PutObject": ["target or receptacleObjectId"],
        }
        default_object_ref_actions = {
            "PickupObject", "OpenObject", "CloseObject", "ToggleObjectOn", "ToggleObjectOff",
            "BreakObject", "SliceObject", "UseUpObject", "DirtyObject", "CleanObject",
            "FillObjectWithLiquid", "EmptyLiquidFromObject", "CookObject", "PushObject", "PullObject"
        }
        property_rules = {
            "OpenObject": "requires openable=True",
            "CloseObject": "requires openable=True and currently open",
            "ToggleObjectOn": "requires toggleable=True",
            "ToggleObjectOff": "requires toggleable=True",
            "PickupObject": "requires pickupable=True and a free hand",
            "PutObject": "requires a receptacle target",
            "SliceObject": "requires sliceable=True and a knife",
            "CookObject": "requires cookable=True",
            "FillObjectWithLiquid": "requires canFillWithLiquid=True",
            "EmptyLiquidFromObject": "requires isFilled=True",
        }
        lines = []
        for action in ["NavigateToObject", "NavigateToLocation"] + self.allowed_task_actions:
            fields = list(explicit_fields.get(action, []))
            if action in default_object_ref_actions:
                fields = ["objectType or objectId"]
            validity = property_rules.get(action, "use only when metadata supports the action")
            reqs = get_action_requirements(action).get("requires", [])
            lines.append(f"- {action}: fields={fields or ['none']}; preconditions={reqs or ['none']}; validity={validity}")
        return "\n".join(lines)

    def _format_metadata(self, summary):
        lines = []

        # Visible objects (safe access)
        lines.append("VISIBLE OBJECTS:")
        visible_objs = summary.get("visible_objects", {})
        if isinstance(visible_objs, dict):
            for obj_type, count in visible_objs.items():
                lines.append(f"- {obj_type}: {count}")
        else:
            lines.append("(none available in metadata)")

        # Key object states
        lines.append("\nOBJECT STATES (by type):")
        object_states = summary.get("type_states", {})
        if isinstance(object_states, dict):
            for obj_type, states in object_states.items():
                if isinstance(states, dict):
                    state_str = ", ".join([f"{k}={v}" for k, v in states.items()
                                           if k in (
                                               "isOpen", "isToggled",
                                               "pickupable", "openable", "toggleable", "receptacle",
                                               "isSliced", "isCooked", "isDirty"
                                           )])
                    if state_str:
                        lines.append(f"- {obj_type}: {state_str}")

        # Object locations
        lines.append("\nOBJECT LOCATIONS (omniscient):")
        obj_locs = summary.get("object_locations", {})
        if isinstance(obj_locs, dict):
            for obj_type, location in obj_locs.items():
                if location:
                    lines.append(f"- {obj_type} is in/on {location}")

        # Available objects
        lines.append("\nAVAILABLE OBJECT TYPES:")
        available = summary.get("available_objects", [])
        if available:
            lines.append(", ".join(sorted(available)[:80]))
        else:
            lines.append("(none)")

        return "\n".join(lines)

    def _format_object_instances(self, summary: Dict) -> str:
        lines = []
        for obj_type, items in (summary.get("object_instances", {}) or {}).items():
            compact = []
            for item in items[:3]:
                compact.append(
                    f"{item.get('objectId')} "
                    f"(visible={item.get('visible')}, pickupable={item.get('pickupable')}, "
                    f"openable={item.get('openable')}, toggleable={item.get('toggleable')}, "
                    f"receptacle={item.get('receptacle')}, parents={item.get('parentReceptacles')})"
                )
            if compact:
                lines.append(f"- {obj_type}: " + "; ".join(compact))
        return "\n".join(lines) if lines else "(none)"

    def _get_instance_by_id(self, metadata_summary: Dict, object_id: str) -> Optional[Dict]:
        return (metadata_summary.get("object_states", {}) or {}).get(object_id)

    def _type_has_property(self, metadata_summary: Dict, obj_type: str, prop: str) -> bool:
        states = metadata_summary.get("type_states", {}) or {}
        return bool((states.get(obj_type) or {}).get(prop, False))

    def _object_type_aliases(self, obj_type: str) -> List[str]:
        text = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(obj_type or "")).lower()
        aliases = {text, text.replace(" ", ""), text.replace(" ", "_")}
        if text.endswith(" control"):
            aliases.add(text.replace(" control", ""))
        if "television" in text:
            aliases.add("tv")
        return sorted(aliases)

    def _match_objects_in_text(self, instruction: str, metadata_summary: Dict) -> List[str]:
        text = f" {re.sub(r'[^a-z0-9]+', ' ', instruction.lower())} "
        matches: List[str] = []
        for obj_type in metadata_summary.get("available_objects", []):
            aliases = self._object_type_aliases(obj_type)
            normalized_aliases = [re.sub(r"[^a-z0-9]+", " ", alias).strip() for alias in aliases]
            if any(f" {alias} " in text for alias in normalized_aliases if alias):
                matches.append(str(obj_type))
        return sorted(matches, key=len, reverse=True)

    def _pick_retrieval_target(self, matches: List[str], metadata_summary: Dict) -> Optional[str]:
        for obj_type in matches:
            if self._type_has_property(metadata_summary, obj_type, "pickupable"):
                return obj_type
        return matches[0] if matches else None

    def _pick_slice_target(self, matches: List[str], metadata_summary: Dict) -> Optional[str]:
        for obj_type in matches:
            if self._type_has_property(metadata_summary, obj_type, "sliceable"):
                return obj_type
        return None

    def _pick_receptacle_target(self, matches: List[str], metadata_summary: Dict) -> Optional[str]:
        for obj_type in matches:
            if self._type_has_property(metadata_summary, obj_type, "receptacle") or self._type_has_property(metadata_summary, obj_type, "openable"):
                return obj_type
        return matches[0] if matches else None

    def _build_retrieval_plan(self, target_obj: str, metadata_summary: Dict) -> List[Dict]:
        path = self.analyzer.find_object_path(target_obj)
        if not path or not path.get("accessible", False):
            return []
        if path.get("in_inventory", False):
            return []

        out: List[Dict] = []
        parent_containers = path.get("parent_containers") or []
        for container in parent_containers:
            if container:
                self._append_nav_if_needed(out, container)
                if self._type_has_property(metadata_summary, container, "openable") and not self._type_has_property(metadata_summary, container, "isOpen"):
                    out.append({"action": "OpenObject", "objectType": container})

        self._append_nav_if_needed(out, target_obj)
        out.append({"action": "PickupObject", "objectType": target_obj})
        return out

    def _build_placement_plan(self, target: str, metadata_summary: Dict) -> List[Dict]:
        held = self._holding_object(metadata_summary)
        if not held:
            return []
        out: List[Dict] = []
        self._append_nav_if_needed(out, target)
        if self._type_has_property(metadata_summary, target, "openable") and not self._type_has_property(metadata_summary, target, "isOpen"):
            out.append({"action": "OpenObject", "objectType": target})
        out.append({"action": "PutObject", "objectType": held, "target": target})
        return out

    def _build_make_coffee_plan(self, metadata_summary: Dict) -> List[Dict]:
        available = set(metadata_summary.get("available_objects", []) or [])
        if "CoffeeMachine" not in available:
            return []

        out: List[Dict] = []
        held = self._holding_object(metadata_summary)

        if held != "Mug":
            if held:
                self._append_stow_steps(out, held, metadata_summary)
            if "Mug" in available:
                self._append_nav_if_needed(out, "Mug")
                out.append({"action": "PickupObject", "objectType": "Mug"})
                held = "Mug"
            else:
                held = None

        self._append_nav_if_needed(out, "CoffeeMachine")
        if held == "Mug":
            out.append({"action": "PutObject", "objectType": "Mug", "target": "CoffeeMachine"})
        out.append({"action": "ToggleObjectOn", "objectType": "CoffeeMachine"})
        return out

    def _build_slice_plan(self, target_obj: str, metadata_summary: Dict) -> List[Dict]:
        if not target_obj:
            return []
        out: List[Dict] = []
        held = self._holding_object(metadata_summary)
        held = self._ensure_tool_for_slice(out, metadata_summary, held)
        if held not in {"Knife", "ButterKnife"}:
            return []
        self._append_nav_if_needed(out, target_obj)
        out.append({"action": "SliceObject", "objectType": target_obj})
        return out

    def _rule_based_intent_plan(self, instruction: str, metadata_summary: Dict) -> List[Dict]:
        text = (instruction or "").lower()
        matches = self._match_objects_in_text(text, metadata_summary)
        retrieval_verbs = ("get", "pick", "pickup", "grab", "take", "bring")
        place_verbs = ("put", "place", "set", "drop")
        nav_verbs = ("go to", "navigate to", "move to", "approach")
        slice_verbs = ("slice", "cut", "chop")

        if "coffee" in text and any(v in text for v in ("make", "brew", "prepare")):
            return self._build_make_coffee_plan(metadata_summary)

        if any(v in text for v in slice_verbs):
            target = self._pick_slice_target(matches, metadata_summary)
            if target:
                return self._build_slice_plan(target, metadata_summary)

        if text.startswith(nav_verbs):
            target = self._pick_receptacle_target(matches, metadata_summary)
            if target:
                return [{"action": "NavigateToObject", "objectType": target}]

        if any(v in text for v in ("turn on", "switch on", "enable")):
            target = self._pick_receptacle_target(matches, metadata_summary)
            if target:
                return [{"action": "NavigateToObject", "objectType": target}, {"action": "ToggleObjectOn", "objectType": target}]

        if any(v in text for v in ("turn off", "switch off", "disable")):
            target = self._pick_receptacle_target(matches, metadata_summary)
            if target:
                return [{"action": "NavigateToObject", "objectType": target}, {"action": "ToggleObjectOff", "objectType": target}]

        if "open" in text:
            target = self._pick_receptacle_target(matches, metadata_summary)
            if target:
                return [{"action": "NavigateToObject", "objectType": target}, {"action": "OpenObject", "objectType": target}]

        if "close" in text or "shut" in text:
            target = self._pick_receptacle_target(matches, metadata_summary)
            if target:
                return [{"action": "NavigateToObject", "objectType": target}, {"action": "CloseObject", "objectType": target}]

        if any(v in text for v in retrieval_verbs):
            target = self._pick_retrieval_target(matches, metadata_summary)
            if target:
                return self._build_retrieval_plan(target, metadata_summary)

        if any(v in text for v in place_verbs):
            target = self._pick_receptacle_target(matches, metadata_summary)
            if target:
                return self._build_placement_plan(target, metadata_summary)

        return []

    def _check_action_schema(self, step: Dict) -> Optional[str]:
        action = str(step.get("action", "")).strip()
        if not action:
            return "missing action"
        if action == "NavigateToObject":
            if not step.get("objectType") and not step.get("objectId"):
                return "NavigateToObject requires objectType or objectId"
        elif action == "NavigateToLocation":
            if step.get("x") is None or step.get("z") is None:
                return "NavigateToLocation requires x and z"
        elif action == "PutObject":
            if not step.get("target") and not step.get("receptacleObjectId"):
                return "PutObject requires target or receptacleObjectId"
        elif action in {
            "PickupObject", "OpenObject", "CloseObject", "ToggleObjectOn", "ToggleObjectOff",
            "BreakObject", "SliceObject", "UseUpObject", "DirtyObject", "CleanObject",
            "FillObjectWithLiquid", "EmptyLiquidFromObject", "CookObject", "PushObject", "PullObject"
        }:
            if not step.get("objectType") and not step.get("objectId"):
                return f"{action} requires objectType or objectId"
        return None

    def _validate_plan(self, plan, metadata_summary, return_diagnostics=False):
        validated = []
        dropped = []
        available_objects = set(metadata_summary["available_objects"])
        states_by_id = metadata_summary.get("object_states", {}) or {}

        supported_actions = set(self.supported_actions)

        for step in plan:
            if not isinstance(step, dict):
                dropped.append({"step": step, "reason": "step is not a JSON object"})
                continue

            action = step.get("action")
            obj_type = step.get("objectType")
            object_id = step.get("objectId")
            target = step.get("target")
            receptacle_object_id = step.get("receptacleObjectId")

            if action not in supported_actions:
                print(f"⚠️  Skipping unsupported action: {action}")
                dropped.append({"step": step, "reason": f"unsupported action '{action}'"})
                continue

            schema_error = self._check_action_schema(step)
            if schema_error:
                dropped.append({"step": step, "reason": schema_error})
                continue

            obj_state = states_by_id.get(object_id) if object_id else None
            if object_id and not obj_state:
                dropped.append({"step": step, "reason": f"objectId '{object_id}' not in scene metadata"})
                continue
            if obj_type and not object_id and obj_type not in available_objects:
                dropped.append({"step": step, "reason": f"objectType '{obj_type}' not in scene"})
                continue

            recep_state = states_by_id.get(receptacle_object_id) if receptacle_object_id else None
            if receptacle_object_id and not recep_state:
                dropped.append({"step": step, "reason": f"receptacleObjectId '{receptacle_object_id}' not in scene metadata"})
                continue
            if target and not receptacle_object_id and target not in available_objects:
                dropped.append({"step": step, "reason": f"target '{target}' not in scene"})
                continue

            check_type = obj_state.get("type") if obj_state else obj_type
            if action == "OpenObject":
                if obj_state and not obj_state.get("openable", False):
                    dropped.append({"step": step, "reason": f"{action} target is not openable"})
                    continue
                if not obj_state and not self._type_has_property(metadata_summary, check_type, "openable"):
                    dropped.append({"step": step, "reason": f"{action} target type is not openable"})
                    continue
                if obj_state and obj_state.get("isOpen", False):
                    dropped.append({"step": step, "reason": "OpenObject target is already open"})
                    continue
            if action == "CloseObject":
                if obj_state and not obj_state.get("openable", False):
                    dropped.append({"step": step, "reason": f"{action} target is not openable"})
                    continue
                if not obj_state and not self._type_has_property(metadata_summary, check_type, "openable"):
                    dropped.append({"step": step, "reason": f"{action} target type is not openable"})
                    continue
                if obj_state and not obj_state.get("isOpen", False):
                    dropped.append({"step": step, "reason": "CloseObject target is already closed"})
                    continue
            if action in {"ToggleObjectOn", "ToggleObjectOff"}:
                if obj_state and not obj_state.get("toggleable", False):
                    dropped.append({"step": step, "reason": f"{action} target is not toggleable"})
                    continue
                if not obj_state and not self._type_has_property(metadata_summary, check_type, "toggleable"):
                    dropped.append({"step": step, "reason": f"{action} target type is not toggleable"})
                    continue
            if action == "PickupObject":
                if obj_state and not obj_state.get("pickupable", False):
                    dropped.append({"step": step, "reason": "PickupObject target is not pickupable"})
                    continue
                if not obj_state and not self._type_has_property(metadata_summary, check_type, "pickupable"):
                    dropped.append({"step": step, "reason": "PickupObject target type is not pickupable"})
                    continue
                if metadata_summary.get("inventory"):
                    dropped.append({"step": step, "reason": "PickupObject requires a free hand"})
                    continue
            if action == "SliceObject" and check_type and not self._type_has_property(metadata_summary, check_type, "sliceable"):
                dropped.append({"step": step, "reason": "SliceObject target type is not sliceable"})
                continue
            if action == "CookObject" and check_type and not self._type_has_property(metadata_summary, check_type, "cookable"):
                dropped.append({"step": step, "reason": "CookObject target type is not cookable"})
                continue
            if action == "FillObjectWithLiquid" and check_type and not self._type_has_property(metadata_summary, check_type, "canFillWithLiquid"):
                dropped.append({"step": step, "reason": "FillObjectWithLiquid target type cannot be filled"})
                continue
            if action == "EmptyLiquidFromObject" and check_type and not self._type_has_property(metadata_summary, check_type, "isFilled"):
                dropped.append({"step": step, "reason": "EmptyLiquidFromObject target is not filled"})
                continue
            if action == "PutObject":
                recep_type = recep_state.get("type") if recep_state else target
                if recep_state and not recep_state.get("receptacle", False):
                    dropped.append({"step": step, "reason": "PutObject receptacleObjectId is not a receptacle"})
                    continue
                if recep_type and not recep_state and not self._type_has_property(metadata_summary, recep_type, "receptacle"):
                    dropped.append({"step": step, "reason": "PutObject target is not a receptacle"})
                    continue

            validated.append(step)

        if return_diagnostics:
            return validated, dropped
        return validated

    def _holding_object(self, metadata_summary: Dict) -> Optional[str]:
        inv = metadata_summary.get("inventory", []) or []
        if not inv:
            return None
        return str(inv[0])

    def _is_openable_type(self, metadata_summary: Dict, obj_type: str) -> bool:
        if not obj_type:
            return False
        states = metadata_summary.get("object_states", {}) or {}
        for st in states.values():
            if str(st.get("type", "")) == obj_type and bool(st.get("openable", False)):
                return True
        return False

    def _choose_stow_receptacle(self, metadata_summary: Dict) -> Optional[str]:
        preferred = [
            "CounterTop", "DiningTable", "CoffeeTable", "Desk", "Table",
            "Cabinet", "Shelf", "Sink", "SinkBasin"
        ]
        available = set(metadata_summary.get("available_objects", []) or [])
        for name in preferred:
            if name in available:
                return name
        # fallback to any likely receptacle-like type name
        for name in sorted(list(available)):
            if any(k in name for k in ("Table", "Counter", "Shelf", "Cabinet", "Sink", "Basin")):
                return name
        return None

    def _append_nav_if_needed(self, out: List[Dict], object_type: str):
        if not object_type:
            return
        if out and out[-1].get("action") == "NavigateToObject" and out[-1].get("objectType") == object_type:
            return
        out.append({"action": "NavigateToObject", "objectType": object_type})

    def _append_stow_steps(self, out: List[Dict], held: str, metadata_summary: Dict) -> bool:
        receptacle = self._choose_stow_receptacle(metadata_summary)
        if receptacle:
            self._append_nav_if_needed(out, receptacle)
            out.append({"action": "PutObject", "objectType": held, "target": receptacle})
            return True
        out.append({"action": "DropHandObject", "objectType": held})
        return True

    def _ensure_tool_for_slice(self, out: List[Dict], metadata_summary: Dict, held: Optional[str]) -> Optional[str]:
        knives = {"Knife", "ButterKnife"}
        if held in knives:
            return held

        if held:
            self._append_stow_steps(out, held, metadata_summary)
            held = None

        available = set(metadata_summary.get("available_objects", []) or [])
        tool = "Knife" if "Knife" in available else ("ButterKnife" if "ButterKnife" in available else None)
        if tool:
            self._append_nav_if_needed(out, tool)
            out.append({"action": "PickupObject", "objectType": tool})
            return tool
        return held

    def _stabilize_plan(self, plan: List[Dict], metadata_summary: Dict) -> List[Dict]:
        """
        Strong post-LLM stabilization:
        - Enforce hand-state preconditions.
        - Inject navigation before interactions.
        - Open receptacles before placement when needed.
        """
        if not plan:
            return []

        # Conservative free-hand assumption to avoid destructive stow behavior.
        free_hand_actions = set()
        interact_actions = free_hand_actions | {"PickupObject", "PutObject", "SliceObject"}

        out: List[Dict] = []
        held = self._holding_object(metadata_summary)

        for raw_step in plan:
            step = dict(raw_step)
            action = str(step.get("action", ""))
            obj_type = step.get("objectType")
            target = step.get("target")
            object_id = step.get("objectId")
            receptacle_object_id = step.get("receptacleObjectId")
            obj_state = self._get_instance_by_id(metadata_summary, object_id) if object_id else None
            recep_state = self._get_instance_by_id(metadata_summary, receptacle_object_id) if receptacle_object_id else None

            if not obj_type and obj_state:
                obj_type = str(obj_state.get("type", "")) or None
                if obj_type:
                    step["objectType"] = obj_type

            if not target and recep_state:
                target = str(recep_state.get("type", "")) or None
                if target:
                    step["target"] = target

            if action == "SliceObject":
                held = self._ensure_tool_for_slice(out, metadata_summary, held)
                if obj_type:
                    self._append_nav_if_needed(out, obj_type)
                out.append(step)
                continue

            if action in free_hand_actions and held:
                self._append_stow_steps(out, held, metadata_summary)
                held = None

            if action == "PickupObject":
                if held and obj_type and held != obj_type:
                    self._append_stow_steps(out, held, metadata_summary)
                    held = None
                if obj_type:
                    self._append_nav_if_needed(out, obj_type)
                out.append(step)
                if obj_type:
                    held = str(obj_type)
                continue

            if action == "PutObject":
                # Align planned object with actual held object when available.
                if held and obj_type and held != obj_type:
                    step["objectType"] = held
                elif held and not obj_type:
                    step["objectType"] = held

                if target:
                    self._append_nav_if_needed(out, target)
                    if self._is_openable_type(metadata_summary, str(target)):
                        if not (out and out[-1].get("action") == "OpenObject" and out[-1].get("objectType") == target):
                            out.append({"action": "OpenObject", "objectType": target})
                out.append(step)
                held = None
                continue

            if action in interact_actions and obj_type:
                self._append_nav_if_needed(out, str(obj_type))

            out.append(step)

            if action in {"DropHandObject", "ThrowObject"}:
                held = None

        return out

    def _optimize_plan_sequence(self, plan: List[Dict]) -> List[Dict]:
        """
        Remove local redundancies that commonly cause failures or inefficiency:
        - duplicate consecutive NavigateToObject/OpenObject steps
        - repeated OpenObject for same target unless there was a CloseObject in between
        """
        if not plan:
            return []

        optimized: List[Dict] = []
        open_state: Dict[str, bool] = {}

        for step in plan:
            if not isinstance(step, dict):
                continue
            action = step.get("action")
            obj = step.get("objectType")

            if optimized:
                prev = optimized[-1]
                if (
                    prev.get("action") == action and
                    prev.get("objectType") == obj and
                    prev.get("target") == step.get("target")
                ):
                    # Exact adjacent duplicate.
                    continue

            if action == "OpenObject" and obj:
                if open_state.get(str(obj), False):
                    continue
                open_state[str(obj)] = True
            elif action == "CloseObject" and obj:
                open_state[str(obj)] = False

            optimized.append(step)

        return optimized

    def _repair_plan_autonomously(self, instruction, original_plan, dropped_reasons, metadata_summary, memory_context=None):
        """Ask the LLM to repair invalid plan steps using validator feedback."""
        available_objects = ", ".join(sorted(metadata_summary.get("available_objects", [])))
        dropped_json = json.dumps(dropped_reasons[:20], ensure_ascii=True)
        plan_json = json.dumps(original_plan, ensure_ascii=True)
        metadata_str = self._format_metadata(metadata_summary)
        inventory_str = ", ".join(metadata_summary["inventory"]) if metadata_summary.get("inventory") else "empty"

        system_prompt = SMART_PLANNER_PROMPT.format(
            metadata_summary=metadata_str,
            inventory=inventory_str,
        )

        user_prompt = (
            f"Instruction: {instruction}\n"
            f"AVAILABLE OBJECT TYPES (must use exact names): {available_objects}\n\n"
            f"INVALID PLAN TO FIX:\n{plan_json}\n\n"
            f"VALIDATION ERRORS:\n{dropped_json}\n\n"
        )
        if memory_context:
            user_prompt += f"MEMORY CONTEXT:\n{memory_context}\n\n"
        user_prompt += (
            "Repair the plan autonomously.\n"
            "Rules:\n"
            "- Keep valid steps.\n"
            "- Replace placeholders like None/Object with real scene object types.\n"
            "- Remove impossible steps only if no valid object exists.\n"
            "- Return only valid JSON with {reasoning, plan}.\n"
        )

        for _ in range(self.max_autonomous_repairs):
            try:
                response = call_llm(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=0.0
                )
                repaired_data = parse_llm_json(response)
                repaired_plan = repaired_data.get("plan", [])
                validated, dropped = self._validate_plan(repaired_plan, metadata_summary, return_diagnostics=True)
                if validated:
                    print("🤖 Autonomous plan repair succeeded.")
                    return validated
                user_prompt += f"\nRepair attempt still invalid. New errors:\n{json.dumps(dropped[:20], ensure_ascii=True)}\n"
            except Exception:
                break

        print("⚠️ Autonomous repair failed; falling back to rule-based planner.")
        return self.generate_plan_without_llm(instruction)
