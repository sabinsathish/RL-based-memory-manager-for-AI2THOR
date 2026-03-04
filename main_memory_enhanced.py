"""
AI2-THOR Agent with Local Memory System
Integrated with episodic, semantic, and procedural memory
"""

from ai2thor.controller import Controller
import json
import re
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from llm_client import call_policy, call_llm
from dialogue_router import route_user_input
from intent_inference import infer_goal
from planner import resolve_goal
from executor import execute_plan
from env_utils import get_all_object_types

from smart_planner import SmartPlanner
from memory_system import AgentMemorySystem
from memory_integration import MemoryAwareExecutor, MemoryPromptBuilder
from session_cache_memory import SessionCacheMemory
from rl_task_policy import RLTaskPolicy
from config import LLM_CONFIG


class MemoryEnhancedAgent:
    def __init__(self, scene: str = "FloorPlan1"):
        """Initialize the agent with controller and memory system"""
        try:
            # Initialize controller - auto-starts in modern AI2-THOR
            self.controller = Controller()
            # DO NOT call self.controller.start() - it's deprecated and causes FileExistsError
            # The server starts automatically when Controller() is instantiated
        except Exception as e:
            print(f"⚠️ Warning during controller initialization: {e}")
            raise
        
        try:
            self.controller.reset(scene)
        except Exception as e:
            print(f"⚠️ Warning during scene reset: {e}")
            raise

        self.scene = scene
        self.memory_system = AgentMemorySystem(memory_path="memory")
        self.memory_executor = MemoryAwareExecutor(self.memory_system)
        self.memory_builder = MemoryPromptBuilder(self.memory_system)
        self.rl_task_policy = RLTaskPolicy(self.memory_system.memory_store)

        self.smart_planner = SmartPlanner(self.controller)
        self.session_cache = SessionCacheMemory(max_records=120)
        self.conversation_history: List[Dict[str, str]] = []
        self.last_action_outcome: Dict[str, Any] = {}
        self.last_interaction: Dict[str, Any] = {}

    def run(self):
        print("\n🤖 AI2-THOR Smart Agent Ready")
        print(f"🧠 LLM Model: {LLM_CONFIG.get('model', 'unknown')}")
        print("✨ Features:")
        print("  - Smart metadata analysis for minimal planning")
        print("  - Automatic container detection (e.g., 'get egg from fridge')")
        print("  - Intelligent action skipping (avoids redundant steps)")
        print("  - Memory-based adaptation + method cooldown for failing planners")
        print("  - Dynamic dialogue router (TASK / INFO / CLARIFY / CONTROL)")
        print("\nBasic Tasks:")
        print("  - 'cleanup' to forget old memories")
        print("  - 'list objects' to see objects in current scene")
        print("  - 'scene <n>' to change scene")
        print("  - Natural tasks like 'get me an egg from the fridge'")
        print("\nCommands:")
        print("  - Type natural language instructions")
        print("  - 'scene <n>' to change scene")
        print("  - 'list objects' to see objects in current scene")
        print("  - 'memory summary|prefs|feedback [n]|episodic [n]' to inspect memory")
        print("  - 'memory clear' to delete stored memory")
        print("  - 'cleanup' to forget old memories")
        print("  - 'exit' to quit\n")

        while True:
            try:
                instruction = input("🧠👁️ > ").strip()
                if not instruction:
                    continue

                if self._is_feedback_message(instruction):
                    handled = self._handle_feedback_message(instruction)
                    if handled:
                        continue

                local_control = self._normalize_local_control_command(instruction)
                if local_control is not None:
                    should_exit = self._handle_control_command(local_control, {})
                    if should_exit:
                        break
                    continue

                route = self._route_input(instruction)
                mode = route.get("mode", "INFO")

                if mode in {"INFO", "CLARIFY"} and self._should_force_task_from_metadata(instruction):
                    route["mode"] = "TASK"
                    raw = route.get("raw") or {}
                    if isinstance(raw, dict):
                        raw["mode"] = "TASK"
                        raw["response"] = ""
                    mode = "TASK"

                if mode == "CONTROL":
                    should_exit = self._handle_control_command(instruction, route)
                    if should_exit:
                        break
                    continue

                if mode in {"INFO", "CLARIFY"}:
                    self.answer_info(instruction, route)
                    continue

                self.process_instruction(instruction, policy_decision=route.get("raw"))

            except KeyboardInterrupt:
                print("\n\n👋 Shutting down...")
                break
            except Exception as e:
                print(f"🔥 Error: {e}")
                import traceback
                traceback.print_exc()

        self.shutdown()

    def shutdown(self):
        """Gracefully shutdown the agent"""
        try:
            if hasattr(self, 'controller') and self.controller:
                self.controller.stop()
                print("✅ Controller stopped")
        except Exception as e:
            print(f"⚠️ Error during shutdown: {e}")

    def change_scene(self, scene_name: str):
        """Change to a different scene"""
        try:
            self.controller.reset(scene_name)
            self.scene = scene_name
            print(f"✅ Scene changed to {scene_name}")
        except Exception as e:
            print(f"❌ Failed to change scene: {e}")

    def list_objects(self):
        """List all objects in the current scene"""
        try:
            objs = get_all_object_types(self.controller)
            print("\n📦 Object types in scene:")
            for o in sorted(list(objs)):
                print(" -", o)
        except Exception as e:
            print(f"❌ Failed to list objects: {e}")

    def _route_input(self, instruction: str) -> Dict[str, Any]:
        memory_snippets = self.memory_system.get_policy_memory_snippets(instruction, self.scene, limit=8)
        pref_rules = self.memory_system.get_preference_rules(limit=4)
        memory_snippets += [f"PreferenceRule: {p}" for p in pref_rules]
        return route_user_input(
            user_text=instruction,
            conversation_context=self.conversation_history[-8:],
            scene_state_summary=self._scene_state_summary(),
            memory_snippets=memory_snippets,
            last_action_outcome=self.last_action_outcome,
        )

    def _normalize_local_control_command(self, instruction: str) -> Optional[str]:
        t = (instruction or "").strip().lower()
        if not t:
            return None

        direct = {
            "exit", "quit", "help", "list objects", "cleanup", "clear memory",
            "memory", "memory summary", "memory clear",
        }
        if t in direct or t.startswith("scene ") or t.startswith("memory "):
            return t

        if t in {"show memory", "view memory", "stored memory", "see memory"}:
            return "memory summary"
        if t in {"stored memory of tasks", "show stored memory of tasks", "task memory", "memory tasks"}:
            return "memory episodic"
        if t in {"show feedback memory", "memory of feedback"}:
            return "memory feedback"
        if t in {"show preferences", "memory preferences"}:
            return "memory prefs"

        return None

    def _handle_control_command(self, instruction: str, route: Dict[str, Any]) -> bool:
        t = instruction.lower().strip()

        if t in {"exit", "quit"}:
            return True

        if t.startswith("scene "):
            new_scene = instruction.split(" ", 1)[1].strip()
            if new_scene:
                self.change_scene(new_scene)
                return False

        if t == "list objects":
            self.list_objects()
            return False

        if t == "cleanup":
            self.memory_system.cleanup_memories()
            print("✅ Memory cleanup done")
            return False

        if t == "clear memory":
            self.memory_system.clear_all_memories()
            return False

        if t.startswith("memory"):
            parts = t.split()
            if len(parts) == 1 or (len(parts) >= 2 and parts[1] == "summary"):
                self.memory_system.print_memory_summary()
                return False

            sub = parts[1]

            if sub in {"prefs", "preferences"}:
                prefs = self.memory_system.get_preference_rules(limit=50)
                print("\n🧠 Preference Rules")
                if not prefs:
                    print(" - (none)")
                    return False
                for pref in prefs:
                    print(" -", pref)
                return False

            if sub == "feedback":
                n = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else 10
                rows = self.memory_system.get_recent_feedback(limit=n)
                print(f"\n🧾 Last {len(rows)} feedback records")
                if not rows:
                    print(" - (none)")
                    return False
                for row in rows:
                    ts = datetime.utcfromtimestamp(row["timestamp"]).isoformat() if row["timestamp"] else "unknown"
                    print(
                        " - "
                        f"{ts} | scene={row['scene'] or 'unknown'} | mode={row['chosen_mode'] or 'unknown'} "
                        f"| feedback={row['feedback_value']} | msg={row['user_message']!r} "
                        f"| reason={row['feedback_reason'] or '-'}"
                    )
                return False

            if sub in {"episodic", "episodes"}:
                n = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else 10
                rows = self.memory_system.get_recent_episodic_memories(limit=n)
                print(f"\n📚 Last {len(rows)} episodic memories")
                if not rows:
                    print(" - (none)")
                    return False
                for row in rows:
                    ts = datetime.utcfromtimestamp(row["timestamp"]).isoformat() if row["timestamp"] else "unknown"
                    print(
                        " - "
                        f"{ts} | scene={row['scene'] or 'unknown'} | goal={row['goal'] or 'unknown'} "
                        f"| success={row['success']} | steps={row['steps']}"
                    )
                return False

            if sub == "clear":
                self.memory_system.clear_all_memories()
                return False

            print("Commands: memory summary | memory prefs | memory feedback [n] | memory episodic [n] | memory clear")
            return False

        if t == "help":
            print("Commands: scene <n>, list objects, memory summary|prefs|feedback [n]|episodic [n]|clear, cleanup, exit")
            return False

        response = route.get("response", "").strip() or "Control command not recognized. Type 'help'."
        print(f"💬 {response}")
        self._append_history("assistant", response)
        self.last_action_outcome = {"success": True, "message": response, "mode": "CONTROL"}
        return False

    def answer_info(self, question: str, route: Optional[Dict[str, Any]] = None):
        self._append_history("user", question)

        response = ""
        if route:
            response = str(route.get("response", "")).strip()

        if not response:
            decision = self._call_policy(
                question,
                policy_addon=(
                    "Answer as INFO only. Do not convert this into a task. "
                    "If relevant, use the scene summary in your answer."
                ),
            )
            response = str(decision.get("response", "")).strip()

        if not response:
            response = "I need a bit more detail to answer that question."

        print(f"💬 {response}")
        self._append_history("assistant", response)
        self.last_action_outcome = {"success": True, "message": response, "mode": "INFO"}

    def process_instruction(self, instruction: str, policy_decision: Optional[Dict[str, Any]] = None):
        """Process a user instruction via policy routing."""
        task_id = str(uuid.uuid4())[:8]
        self._append_history("user", instruction)
        force_alternate_strategy = False

        try:
            if policy_decision is None:
                print("\n🧭 Policy routing...")
                policy_decision = self._call_policy(instruction)
            mode = policy_decision.get("mode", "INFO")
            self.last_interaction = {
                "instruction": instruction,
                "policy_decision": policy_decision,
                "plan_summary": "",
                "success": None,
            }

            if policy_decision.get("ask_confirmation", False):
                question = policy_decision.get("response") or "Do you want me to proceed?"
                print(f"❓ {question}")
                confirm = input("Proceed? [y/N]: ").strip().lower()
                if confirm not in {"y", "yes"}:
                    print("⏸️ Cancelled.")
                    self._append_history("assistant", "Cancelled by user confirmation gate.")
                    self.last_action_outcome = {
                        "success": False,
                        "message": "User declined confirmation",
                        "mode": "CLARIFY",
                    }
                    return

            if mode in {"INFO", "CLARIFY", "CONTROL"}:
                response = policy_decision.get("response", "").strip()
                if not response:
                    response = "I need more details to proceed."
                print(f"💬 {response}")
                self._append_history("assistant", response)
                self.last_interaction["success"] = True
                self.last_action_outcome = {
                    "success": True,
                    "message": response,
                    "mode": mode,
                }
                self._collect_optional_feedback(self.last_interaction)
                return

            if mode != "TASK":
                print("⚠️ Policy mode was invalid, defaulting to INFO.")
                return

            safety = policy_decision.get("safety") or {}
            if bool(safety.get("blocked", False)):
                if self._should_override_policy_block(instruction):
                    print("↻ Policy marked task blocked, but last failure looks transient. Retrying with alternate strategy.")
                    force_alternate_strategy = True
                else:
                    reason = str(safety.get("reason", "")).strip()
                    explain = str(safety.get("explanation", "")).strip()
                    msg = explain or reason or "This task is not possible in the current environment."
                    print(f"🚫 {msg}")
                    self._append_history("assistant", msg)
                    self.last_interaction["success"] = False
                    self.last_action_outcome = {
                        "success": False,
                        "message": msg,
                        "mode": "TASK",
                        "error": reason,
                    }
                    self._collect_optional_feedback(self.last_interaction)
                    return

            print("\n🔍 Analyzing intent...")
            held_object = self._current_held_object()
            goal_data = infer_goal(instruction, held_object=held_object)
            if not goal_data:
                print("⚠️ Could not infer goal")
                self.last_interaction["success"] = False
                self.last_action_outcome = {
                    "success": False,
                    "message": "Could not infer goal",
                    "mode": "TASK",
                }
                return

            objects_in_scene = get_all_object_types(self.controller)
            resolved = resolve_goal(goal_data, objects_in_scene, held_object=held_object)
            feasible, reason = self._validate_policy_goal_feasibility(
                policy_decision=policy_decision,
                objects_in_scene=objects_in_scene
            )
            if not feasible:
                msg = "I can't find that object in the current floor plan. Please name a different object or task."
                print(f"🚫 {msg}")
                self._append_history("assistant", msg)
                self.last_interaction["success"] = False
                self.last_action_outcome = {
                    "success": False,
                    "message": msg,
                    "mode": "TASK",
                }
                self._collect_optional_feedback(self.last_interaction)
                return

            overall_success = True
            plan_summary_parts: List[str] = []
            resolved_goals = resolved if isinstance(resolved, list) else [resolved]
            for resolved_goal in resolved_goals:
                success = self._handle_single_goal(
                    task_id,
                    instruction,
                    resolved_goal,
                    objects_in_scene,
                    prefer_fallback=force_alternate_strategy,
                    planning_hint=(
                        "Previous attempt failed due to reachability/visibility. "
                        "Prefer robust navigation and avoid redundant steps."
                    ) if force_alternate_strategy else "",
                )
                overall_success = overall_success and success
                plan_summary_parts.append(str(resolved_goal))

            self.last_interaction["plan_summary"] = " | ".join(plan_summary_parts)[:300]
            self.last_interaction["success"] = overall_success
            self.last_action_outcome = {
                "success": overall_success,
                "message": "Task completed" if overall_success else "Task failed",
                "mode": "TASK",
            }
            self._collect_optional_feedback(self.last_interaction)
        
        except Exception as e:
            print(f"❌ Error processing instruction: {e}")
            self.last_action_outcome = {
                "success": False,
                "message": f"Error: {e}",
                "mode": "TASK",
                "error": str(e),
            }
            import traceback
            traceback.print_exc()

    def _handle_single_goal(self,
                            task_id: str,
                            instruction: str,
                            goal: str,
                            objects_in_scene: set,
                            prefer_fallback: bool = False,
                            planning_hint: str = "") -> bool:
        """Handle execution of a single goal"""
        try:
            planner_instruction = goal
            memory_goal = goal
            fallback_instruction = instruction or planner_instruction
            rl_choice = self.rl_task_policy.choose(self.scene, instruction, memory_goal)
            rl_strategy = str(rl_choice.get("strategy", "balanced"))
            rl_signature = str(rl_choice.get("task_signature", ""))
            if rl_choice.get("prefer_fallback", False):
                prefer_fallback = True
            rl_hint = str(rl_choice.get("planning_hint", "")).strip()
            merged_planning_hint = planning_hint.strip() if planning_hint else ""
            if rl_hint:
                merged_planning_hint = (merged_planning_hint + "\n" + rl_hint).strip() if merged_planning_hint else rl_hint
            print(f"\n🎯 Goal: {planner_instruction}")
            print("[DEBUG] Planning for goal:", planner_instruction)

            # Build memory-enhanced planning prompt
            session_cache_context = self.session_cache.get_structured_hint(
                scene=self.scene,
                instruction=instruction,
                goal=memory_goal
            )
            strategy_hints = self.memory_system.get_plan_strategy_hints(
                scene=self.scene,
                instruction=instruction,
                goal=memory_goal,
                limit=8
            )
            failed_plan_context = {
                "avoid_plan_signatures": strategy_hints.get("avoid_plan_signatures", []),
                "failed_signature_counts": strategy_hints.get("failed_signature_counts", {}),
                "recent_failed_plans": strategy_hints.get("recent_failed_plans", []),
            }
            scene_state = self._build_planning_scene_state(goal)
            planning_prompt = self.memory_builder.build_structured_planning_context(
                instruction=instruction,
                scene=self.scene,
                goal=planner_instruction,
                available_objects=list(objects_in_scene),
                scene_state=scene_state,
                last_action_outcome=self.last_action_outcome,
                session_cache_context=session_cache_context,
                failed_plan_context=failed_plan_context,
                strategy_hints={
                    "preferred_success_plan": strategy_hints.get("preferred_success_plan"),
                    "strategic_rules": strategy_hints.get("strategic_rules", []),
                    "recent_failed_plans": strategy_hints.get("recent_failed_plans", []),
                }
            )
            rl_summary = self.rl_task_policy.summarize(self.scene, instruction, memory_goal)
            if rl_summary:
                planning_prompt += "\n\nRL TASK POLICY:\n" + "\n".join(rl_summary)
            if merged_planning_hint:
                planning_prompt += f"\n\nPOLICY RETRY HINT:\n{merged_planning_hint}"

            print("\n🧠 Generating plan (with memory + method reliability)...")
            self.memory_executor.start_task(task_id, self.scene, memory_goal, instruction)

            # Default: LLM planner first. On feedback retry, force alternate strategy.
            use_llm_planner = not prefer_fallback

            plan = None
            if not use_llm_planner:
                stats = self.memory_system.get_planner_method_stats("smart_planner_llm", memory_goal, self.scene)
                print(f"🧠 Skipping LLM planner (cooldown active; consecutive_failures={stats.get('consecutive_failures', 0)}).")
                plan = self.smart_planner.generate_plan_without_llm(fallback_instruction)

                # Record outcome for fallback method
                self.memory_system.record_planner_outcome(
                    method="smart_planner_fallback",
                    goal=memory_goal,
                    scene=self.scene,
                    success=bool(plan),
                    error="" if plan else "fallback produced empty plan"
                )
            else:
                # Use smart planner with memory context
                try:
                    plan = self.smart_planner.generate_plan(planner_instruction, memory_context=planning_prompt)
                    self.memory_system.record_planner_outcome(
                        method="smart_planner_llm",
                        goal=memory_goal,
                        scene=self.scene,
                        success=bool(plan),
                        error="" if plan else "LLM returned empty plan"
                    )
                except Exception as e:
                    err = str(e)
                    print(f"⚠️ Planner LLM failed: {err}")

                    # Record failure
                    self.memory_system.record_planner_outcome(
                        method="smart_planner_llm",
                        goal=memory_goal,
                        scene=self.scene,
                        success=False,
                        error=err
                    )

                    # Fall back immediately
                    plan = self.smart_planner.generate_plan_without_llm(fallback_instruction)
                    self.memory_system.record_planner_outcome(
                        method="smart_planner_fallback",
                        goal=memory_goal,
                        scene=self.scene,
                        success=bool(plan),
                        error="" if plan else "fallback produced empty plan"
                    )

            if not plan:
                if self._is_goal_satisfied_now(instruction, planner_instruction):
                    print("✅ Goal already satisfied, no actions needed!")
                    self.rl_task_policy.update(
                        task_signature=rl_signature,
                        strategy=rl_strategy,
                        success=True,
                        empty_plan=False,
                    )
                    self.session_cache.add_attempt(
                        scene=self.scene,
                        instruction=instruction,
                        goal=memory_goal,
                        plan=[],
                        success=True,
                        message="Goal already satisfied by state verification"
                    )
                    self.memory_executor.complete_task(success=True)
                    return True

                print("⚠️ Planner returned empty plan but goal is not satisfied. Forcing fallback planning.")
                plan = self.smart_planner.generate_plan_without_llm(fallback_instruction)
                self.memory_system.record_planner_outcome(
                    method="smart_planner_fallback",
                    goal=memory_goal,
                    scene=self.scene,
                    success=bool(plan),
                    error="" if plan else "fallback produced empty plan after empty LLM plan"
                )
                if not plan:
                    plan = self._attempt_feedback_guided_replan(
                        instruction=instruction,
                        planner_instruction=planner_instruction,
                        fallback_instruction=fallback_instruction,
                        memory_goal=memory_goal,
                        planning_prompt=planning_prompt,
                        objects_in_scene=objects_in_scene,
                        strategy_hints=strategy_hints,
                        session_cache_context=session_cache_context,
                    )
                if not plan:
                    print("❌ Could not build a valid non-empty plan after feedback-guided retry.")
                    self.rl_task_policy.update(
                        task_signature=rl_signature,
                        strategy=rl_strategy,
                        success=False,
                        empty_plan=True,
                    )
                    self.session_cache.add_attempt(
                        scene=self.scene,
                        instruction=instruction,
                        goal=memory_goal,
                        plan=[],
                        success=False,
                        message="empty plan after fallback"
                    )
                    self.memory_executor.complete_task(success=False)
                    return False

            avoid_sigs = set((failed_plan_context or {}).get("avoid_plan_signatures", []))
            preferred_success = strategy_hints.get("preferred_success_plan") or {}
            preferred_steps = preferred_success.get("steps") if isinstance(preferred_success, dict) else None
            if avoid_sigs:
                current_sig = self._plan_signature(plan)
                if current_sig in avoid_sigs:
                    print("⚠️ Generated a previously failed plan signature. Switching to alternate strategy.")
                    alt_plan = preferred_steps if preferred_steps else (
                        self.smart_planner.generate_plan_without_llm(fallback_instruction)
                        if use_llm_planner
                        else self.smart_planner.generate_plan(
                            planner_instruction,
                            memory_context=planning_prompt + "\n\nDo not repeat failed signatures."
                        )
                    )
                    if alt_plan:
                        alt_sig = self._plan_signature(alt_plan)
                        if alt_sig not in avoid_sigs:
                            plan = alt_plan
            elif preferred_steps and prefer_fallback:
                # On retry path, prefer known successful sequence if available.
                plan = preferred_steps

            print(f"\n📋 Plan ({len(plan)} steps):")
            for i, step in enumerate(plan, 1):
                action = step.get('action', '')
                obj = step.get('objectType', '')
                target = step.get('target', '')
                print(f"  {i}. {action} {obj} {target}".strip())

            # Execute plan
            print("\n⚙️ Executing plan...\n")
            success, message = self._execute_plan_with_memory(plan)

            # Record completion
            self.memory_executor.complete_task(success=success)

            if success:
                print(f"\n✅ Success: {message}")
                self.rl_task_policy.update(
                    task_signature=rl_signature,
                    strategy=rl_strategy,
                    success=True,
                    empty_plan=False,
                    reward_bonus=max(-0.2, -0.02 * len(plan)),
                )
                self.memory_system.record_successful_plan(
                    scene=self.scene,
                    instruction=instruction,
                    goal=memory_goal,
                    plan=plan,
                    duration=0.0
                )
            else:
                print(f"\n❌ Failed: {message}")
                self.rl_task_policy.update(
                    task_signature=rl_signature,
                    strategy=rl_strategy,
                    success=False,
                    empty_plan=False,
                )
                self.memory_system.record_failed_plan(
                    scene=self.scene,
                    instruction=instruction,
                    goal=memory_goal,
                    plan=plan,
                    failure_reason=message
                )

            self.session_cache.add_attempt(
                scene=self.scene,
                instruction=instruction,
                goal=memory_goal,
                plan=plan,
                success=success,
                message=message
            )
            self._append_history("assistant", message)
            return success
        
        except Exception as e:
            print(f"❌ Error in goal handling: {e}")
            self.memory_system.record_failed_plan(
                scene=self.scene,
                instruction=instruction,
                goal=goal,
                plan=[],
                failure_reason=str(e)
            )
            self.session_cache.add_attempt(
                scene=self.scene,
                instruction=instruction,
                goal=goal,
                plan=[],
                success=False,
                message=str(e)
            )
            import traceback
            traceback.print_exc()
            self.memory_executor.complete_task(success=False)
            return False

    def _attempt_feedback_guided_replan(self,
                                        instruction: str,
                                        planner_instruction: str,
                                        fallback_instruction: str,
                                        memory_goal: str,
                                        planning_prompt: str,
                                        objects_in_scene: set,
                                        strategy_hints: Dict[str, Any],
                                        session_cache_context: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Use failure feedback to force one more planning attempt before giving up."""
        print("🔁 Retrying planning with failure feedback...")

        recent_failure_types = session_cache_context.get("recent_failure_types", {}) if isinstance(session_cache_context, dict) else {}
        recent_failed_plans = strategy_hints.get("recent_failed_plans", []) if isinstance(strategy_hints, dict) else []
        strategic_rules = strategy_hints.get("strategic_rules", []) if isinstance(strategy_hints, dict) else []

        feedback_lines = [
            "PLANNER FAILURE FEEDBACK:",
            "- The previous planning attempts returned an empty plan.",
            "- The goal is not currently satisfied.",
            "- You must produce a non-empty executable plan unless the metadata proves the goal is already satisfied.",
            "- Prefer a short alternate strategy and avoid repeating known failed approaches.",
        ]
        if objects_in_scene:
            feedback_lines.append(
                "AVAILABLE OBJECT TYPES: " + ", ".join(sorted(str(obj) for obj in objects_in_scene if obj is not None)[:80])
            )
        if recent_failure_types:
            feedback_lines.append("RECENT FAILURE TYPES: " + json.dumps(recent_failure_types, ensure_ascii=True))
        if strategic_rules:
            feedback_lines.append("STRATEGIC RULES: " + json.dumps(strategic_rules[:4], ensure_ascii=True))
        if recent_failed_plans:
            compact_failed = []
            for item in recent_failed_plans[:2]:
                compact_failed.append({
                    "reason": item.get("reason", ""),
                    "steps": item.get("steps", [])[:6],
                })
            feedback_lines.append("DO NOT REPEAT FAILED PATTERNS: " + json.dumps(compact_failed, ensure_ascii=True))

        retry_context = planning_prompt + "\n\n" + "\n".join(feedback_lines)

        preferred_success = strategy_hints.get("preferred_success_plan") or {}
        preferred_steps = preferred_success.get("steps") if isinstance(preferred_success, dict) else None
        if preferred_steps:
            print("🧠 Reusing preferred successful plan from memory.")
            self.memory_system.record_planner_outcome(
                method="memory_preferred_plan",
                goal=memory_goal,
                scene=self.scene,
                success=True,
                error=""
            )
            return preferred_steps

        try:
            retry_plan = self.smart_planner.generate_plan(fallback_instruction, memory_context=retry_context)
            self.memory_system.record_planner_outcome(
                method="smart_planner_llm_feedback_retry",
                goal=memory_goal,
                scene=self.scene,
                success=bool(retry_plan),
                error="" if retry_plan else "feedback-guided retry returned empty plan"
            )
            if retry_plan:
                return retry_plan
        except Exception as e:
            self.memory_system.record_planner_outcome(
                method="smart_planner_llm_feedback_retry",
                goal=memory_goal,
                scene=self.scene,
                success=False,
                error=str(e)
            )

        retry_plan = self.smart_planner.generate_plan_without_llm(fallback_instruction)
        self.memory_system.record_planner_outcome(
            method="smart_planner_fallback_feedback_retry",
            goal=memory_goal,
            scene=self.scene,
            success=bool(retry_plan),
            error="" if retry_plan else "feedback-guided fallback retry returned empty plan"
        )
        if retry_plan:
            return retry_plan

        if planner_instruction != fallback_instruction:
            retry_plan = self.smart_planner.generate_plan_without_llm(planner_instruction)
            self.memory_system.record_planner_outcome(
                method="smart_planner_symbolic_fallback_retry",
                goal=memory_goal,
                scene=self.scene,
                success=bool(retry_plan),
                error="" if retry_plan else "symbolic fallback retry returned empty plan"
            )
            if retry_plan:
                return retry_plan

        return []

    def _append_history(self, role: str, content: str):
        entry = {"role": role, "content": content.strip()}
        self.conversation_history.append(entry)
        self.conversation_history = self.conversation_history[-12:]

    def _scene_state_summary(self) -> str:
        try:
            event = self.controller.last_event
            if not event or not event.metadata:
                return f"scene={self.scene}"
            md = event.metadata
            held = md.get("inventoryObjects", []) or []
            held_names = [str(o.get("objectType")) for o in held if o.get("objectType")]
            vis = md.get("objects", []) or []
            visible = [str(o.get("objectType")) for o in vis if o.get("visible")]
            return (
                f"scene={self.scene}; held={held_names[:3]}; "
                f"visible_sample={visible[:10]}; agent_pos={md.get('agent', {}).get('position', {})}"
            )
        except Exception:
            return f"scene={self.scene}"

    def _build_planning_scene_state(self, goal: str = "") -> Dict[str, Any]:
        try:
            event = self.controller.last_event
            if not event or not event.metadata:
                return {"goal": goal, "inventory": [], "visible_objects": [], "open_containers": []}
            md = event.metadata
            inventory_objs = md.get("inventoryObjects", []) or []
            objects = md.get("objects", []) or []
            inventory = [str(o.get("objectType")) for o in inventory_objs if o.get("objectType")]
            visible_objects = [str(o.get("objectType")) for o in objects if o.get("visible")]
            open_containers = [
                str(o.get("objectType")) for o in objects
                if o.get("openable") and o.get("isOpen") and o.get("objectType")
            ]
            return {
                "goal": goal,
                "inventory": inventory[:3],
                "held_object": inventory[0] if inventory else None,
                "visible_objects": visible_objects[:12],
                "open_containers": open_containers[:8],
            }
        except Exception:
            return {"goal": goal, "inventory": [], "visible_objects": [], "open_containers": []}

    def _current_held_object(self) -> Optional[str]:
        try:
            event = self.controller.last_event
            if not event or not event.metadata:
                return None
            held = event.metadata.get("inventoryObjects", []) or []
            for obj in held:
                obj_type = obj.get("objectType")
                if obj_type:
                    return str(obj_type)
        except Exception:
            return None
        return None

    def _extract_target_object_from_text(self, text: str, available_objects: set) -> Optional[str]:
        """
        Best-effort target object extraction using known scene object types.
        Chooses the longest matching object type name found in the text.
        """
        text_l = (text or "").lower()
        matches: List[str] = []
        for obj in available_objects:
            name = str(obj or "").strip()
            if not name:
                continue
            n = name.lower()
            if n in text_l:
                matches.append(name)
        if not matches:
            return None
        return sorted(matches, key=lambda s: len(s), reverse=True)[0]

    def _looks_like_actionable_task(self, instruction: str) -> bool:
        text = (instruction or "").strip().lower()
        if not text or text.endswith("?"):
            return False
        verbs = (
            "get", "pick", "pickup", "pick up", "grab", "bring", "open", "close", "shut",
            "put", "place", "drop", "move", "go to", "navigate", "turn on", "turn off",
            "clean", "wash", "wipe", "slice", "cut", "take"
        )
        return any(v in text for v in verbs)

    def _should_force_task_from_metadata(self, instruction: str) -> bool:
        if not self._looks_like_actionable_task(instruction):
            return False
        try:
            objects_in_scene = get_all_object_types(self.controller)
        except Exception:
            return False
        target = self._extract_target_object_from_text(instruction, objects_in_scene)
        if target:
            return True
        held = self._current_held_object()
        text = f" {(instruction or '').strip().lower()} "
        refers_to_held = any(
            token in text for token in (
                " it ", " this ", " that ", " the item ", " the object ",
                " what you're holding ", " what you are holding "
            )
        ) or text.strip().startswith(("it ", "this ", "that "))
        return bool(held and refers_to_held)

    def _plan_signature(self, plan: List[Dict[str, Any]]) -> str:
        norm = []
        for s in (plan or []):
            if not isinstance(s, dict):
                continue
            norm.append({
                "action": str(s.get("action", "")),
                "objectType": str(s.get("objectType", "")),
                "target": str(s.get("target", "")),
            })
        raw = json.dumps(norm, sort_keys=True, ensure_ascii=True)
        import hashlib
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def _is_goal_satisfied_now(self, instruction: str, goal: str) -> bool:
        """
        Deterministic guard against false 'already satisfied' shortcuts.
        Returns True only when current metadata clearly satisfies the requested goal.
        """
        try:
            summary = self.smart_planner.analyzer.analyze_scene()
        except Exception:
            return False

        inventory = {str(x).lower() for x in summary.get("inventory", [])}
        available = set(summary.get("available_objects", []))
        objects = self.controller.last_event.metadata.get("objects", [])

        text = f"{instruction} {goal}".lower()
        target = self._extract_target_object_from_text(text, available)

        retrieval_words = {"get", "pick", "pickup", "take", "bring", "grab"}
        open_words = {"open"}
        close_words = {"close", "shut"}
        on_words = {"turn on", "switch on", "enable"}
        off_words = {"turn off", "switch off", "disable"}

        if any(w in text for w in retrieval_words):
            # Retrieval is satisfied only if a concrete target is in inventory.
            if not target:
                return False
            return target.lower() in inventory

        if any(w in text for w in open_words):
            if not target:
                return False
            return any(
                str(o.get("objectType", "")).lower() == target.lower() and bool(o.get("isOpen", False))
                for o in objects
            )

        if any(w in text for w in close_words):
            if not target:
                return False
            typed = [o for o in objects if str(o.get("objectType", "")).lower() == target.lower()]
            if not typed:
                return False
            return all(not bool(o.get("isOpen", False)) for o in typed if o.get("openable", False))

        if any(w in text for w in on_words):
            if not target:
                return False
            return any(
                str(o.get("objectType", "")).lower() == target.lower() and bool(o.get("isToggled", False))
                for o in objects
            )

        if any(w in text for w in off_words):
            if not target:
                return False
            typed = [o for o in objects if str(o.get("objectType", "")).lower() == target.lower()]
            if not typed:
                return False
            return all(not bool(o.get("isToggled", False)) for o in typed if o.get("toggleable", False))

        # Unknown intent class: do not assume satisfied.
        return False

    def _call_policy(self, instruction: str, policy_addon: str = "") -> Dict[str, Any]:
        structured_packet = self.memory_system.get_structured_policy_packet(
            query=instruction,
            scene=self.scene,
            last_action_outcome=self.last_action_outcome,
            limit=4
        )
        session_hint = self.session_cache.get_structured_hint(
            scene=self.scene,
            instruction=instruction,
            goal=""
        )
        memory_snippets = [
            "STRUCTURED_POLICY_MEMORY_JSON: " + json.dumps(structured_packet, ensure_ascii=True),
            "SESSION_CACHE_HINT_JSON: " + json.dumps(session_hint, ensure_ascii=True),
        ]
        return call_policy(
            user_message=instruction,
            conversation_context=self.conversation_history[-8:],
            scene_state_summary=self._scene_state_summary(),
            memory_snippets=memory_snippets,
            last_action_outcome=self.last_action_outcome,
            policy_addon=policy_addon
        )

    def _is_transient_failure_message(self, msg: str) -> bool:
        t = (msg or "").lower()
        transient_markers = [
            "cannot reach",
            "not found within the specified visibility",
            "visibility",
            "no interactable pose",
            "interactable pose",
            "navigation failed",
            "cannot reach that location",
        ]
        return any(m in t for m in transient_markers)

    def _recent_same_instruction_failures(self, instruction: str, window: int = 8) -> int:
        inst = (instruction or "").strip().lower()
        if not inst:
            return 0
        recent = self.session_cache.records[-max(1, int(window)):]
        cnt = 0
        for r in recent:
            if r.scene != self.scene:
                continue
            if (r.instruction or "").strip().lower() != inst:
                continue
            if not r.success:
                cnt += 1
        return cnt

    def _should_override_policy_block(self, instruction: str) -> bool:
        """
        Prevent deadlocks: if policy blocks a task right after transient execution failures,
        allow one more execution attempt with alternate strategy.
        """
        outcome = self.last_action_outcome or {}
        if bool(outcome.get("success", True)):
            return False
        if str(outcome.get("mode", "")).upper() != "TASK":
            return False

        last_msg = " ".join([
            str(outcome.get("message", "")),
            str(outcome.get("error", "")),
        ])
        if not self._is_transient_failure_message(last_msg):
            return False

        last_instruction = str(self.last_interaction.get("instruction", "")).strip().lower()
        now_instruction = (instruction or "").strip().lower()
        if not now_instruction or last_instruction != now_instruction:
            return False

        # Guardrail: don't loop forever; allow up to 2 consecutive transient retries.
        fail_count = self._recent_same_instruction_failures(instruction, window=10)
        return fail_count <= 2

    def _validate_policy_goal_feasibility(self, policy_decision: Dict[str, Any], objects_in_scene: set) -> Tuple[bool, str]:
        """
        Lightweight metadata validation before planning.
        Checks whether policy-specified object arguments exist in scene object types.
        """
        goal = policy_decision.get("goal") or {}
        if not isinstance(goal, dict):
            return True, ""
        args = goal.get("arguments") or {}
        if not isinstance(args, dict):
            return True, ""

        object_pool = {str(o).lower() for o in objects_in_scene if o is not None}
        if not object_pool:
            return True, ""

        candidate_keys = {"object", "object_type", "objecttype", "item", "target", "container", "location_object"}
        requested: List[str] = []
        for k, v in args.items():
            if str(k).lower() not in candidate_keys:
                continue
            if isinstance(v, str) and v.strip():
                requested.append(v.strip())
            elif isinstance(v, list):
                requested.extend([str(x).strip() for x in v if str(x).strip()])

        for req in requested:
            req_l = req.lower()
            if req_l in object_pool:
                continue
            # permissive fallback: partial match to reduce false negatives
            if any(req_l in obj or obj in req_l for obj in object_pool):
                continue
            return False, f"requested object '{req}' is not available in scene {self.scene}"

        return True, ""

    def _is_feedback_message(self, user_text: str) -> bool:
        t = user_text.strip().lower()
        if not t:
            return False
        if t in {"👍", "👎", "bad", "wrong", "no", "nope", "retry", "again", "different", "dislike"}:
            return True
        phrases = [
            "do it differently",
            "try again",
            "thumbs down",
            "that was bad",
            "that is wrong",
        ]
        if any(p in t for p in phrases):
            return True
        return bool(re.fullmatch(r"(no|bad|wrong)\s+please.*", t))

    def _infer_feedback_reason(self, user_text: str) -> str:
        t = user_text.lower()
        if "too long" in t:
            return "response_too_long"
        if "wrong" in t:
            return "wrong_routing_or_execution"
        if "different" in t or "again" in t or "retry" in t:
            return "requested_alternative"
        if "no" in t or "bad" in t:
            return "negative_feedback"
        return "unspecified"

    def _handle_feedback_message(self, feedback_text: str) -> bool:
        """Handle explicit feedback turns and run fix-policy retry on negative feedback."""
        if not self.last_interaction:
            return False

        t = feedback_text.lower()
        negative_hits = [
            "👎" in feedback_text,
            "bad" in t,
            "wrong" in t,
            "different" in t,
            "retry" in t,
            "again" in t,
            t.strip() in {"no", "nope"},
        ]
        val = -1 if any(negative_hits) else 1
        reason = self._infer_feedback_reason(feedback_text)
        chosen_mode = str(self.last_interaction.get("policy_decision", {}).get("mode", ""))
        self.memory_system.record_interaction_feedback(
            scene=self.scene,
            user_message=str(self.last_interaction.get("instruction", "")),
            chosen_mode=chosen_mode,
            plan_summary=str(self.last_interaction.get("plan_summary", "")),
            outcome_success=self.last_interaction.get("success"),
            feedback_value=val,
            feedback_reason=reason
        )

        if val >= 0:
            print("✅ Feedback saved.")
            return True

        if reason in {"negative_feedback", "unspecified"} and t.strip() in {"bad", "wrong", "no", "nope", "👎", "dislike"}:
            msg = "Negative feedback noted. You can ask 'do it differently' for an immediate policy retry."
            print(f"💬 {msg}")
            self._append_history("assistant", msg)
            self.last_action_outcome = {"success": False, "message": msg, "mode": "CLARIFY"}
            return True

        print("🔁 Re-evaluating with feedback-aware policy...")
        original_instruction = str(self.last_interaction.get("instruction", ""))
        fix_addon = (
            "User gave negative feedback. Propose an alternative mode/plan that avoids the prior mistake. "
            "If TASK, prefer a different strategy and fewer steps. Return JSON only."
        )
        decision = self._call_policy(original_instruction, policy_addon=fix_addon)
        mode = decision.get("mode", "INFO")

        if mode in {"INFO", "CLARIFY", "CONTROL"}:
            msg = decision.get("response", "").strip() or "I will adjust. Please clarify what you want changed."
            print(f"💬 {msg}")
            self._append_history("assistant", msg)
            self.last_action_outcome = {"success": True, "message": msg, "mode": mode}
            return True

        safety = decision.get("safety") or {}
        if bool(safety.get("blocked", False)):
            if not self._should_override_policy_block(original_instruction):
                msg = str(safety.get("explanation") or safety.get("reason") or "Task not possible.")
                print(f"🚫 {msg}")
                self._append_history("assistant", msg)
                self.last_action_outcome = {"success": False, "message": msg, "mode": "TASK"}
                return True
            print("↻ Feedback retry override: safety block appears transient, attempting alternate strategy.")

        # TASK retry with alternate planning strategy (fallback planner first + shorter hint).
        task_id = str(uuid.uuid4())[:8]
        print("⚙️ Retrying task with alternate strategy...")
        held_object = self._current_held_object()
        goal_data = infer_goal(original_instruction, held_object=held_object)
        if not goal_data:
            print("⚠️ Could not infer goal on retry.")
            return True
        objects_in_scene = get_all_object_types(self.controller)
        resolved = resolve_goal(goal_data, objects_in_scene, held_object=held_object)
        retry_goal = resolved[0] if isinstance(resolved, list) and resolved else resolved
        hint = "Prefer a shorter plan and avoid repeating the previous failed approach."
        ok = self._handle_single_goal(
            task_id,
            original_instruction,
            retry_goal,
            objects_in_scene,
            prefer_fallback=True,
            planning_hint=hint,
        )
        self.last_action_outcome = {
            "success": ok,
            "message": "Feedback retry succeeded" if ok else "Feedback retry failed",
            "mode": "TASK",
        }
        return True

    def _collect_optional_feedback(self, interaction: Dict[str, Any]):
        """Collect optional thumbs feedback and persist preference signals."""
        try:
            fb = input("Feedback [good/bad/skip]: ").strip().lower()
        except Exception:
            return
        if not fb or fb in {"skip", "s"}:
            return
        val = 1 if ("👍" in fb or fb in {"y", "yes", "good", "ok"}) else -1
        reason = self._infer_feedback_reason(fb)
        chosen_mode = str(interaction.get("policy_decision", {}).get("mode", ""))
        self.memory_system.record_interaction_feedback(
            scene=self.scene,
            user_message=str(interaction.get("instruction", "")),
            chosen_mode=chosen_mode,
            plan_summary=str(interaction.get("plan_summary", "")),
            outcome_success=interaction.get("success"),
            feedback_value=val,
            feedback_reason=reason
        )
        if val < 0:
            print("🔁 Negative feedback noted. You can ask 'do it differently' for an immediate policy retry.")

    def _execute_plan_with_memory(self, plan: List[Dict]) -> Tuple[bool, str]:
        """Execute plan and track actions for memory"""
        success, message = execute_plan(self.controller, plan, record_callback=self.memory_executor.record_action)
        return success, message


if __name__ == "__main__":
    agent = None
    try:
        agent = MemoryEnhancedAgent(scene="FloorPlan1")
        agent.run()
    except Exception as e:
        print(f"🔥 Fatal error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if agent:
            agent.shutdown()
