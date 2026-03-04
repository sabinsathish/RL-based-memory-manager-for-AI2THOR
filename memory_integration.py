"""
Memory Integration Module
Connects AgentMemorySystem to AI2-THOR execution pipeline
"""

import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple
from memory_system import AgentMemorySystem


class MemoryAwareExecutor:
    """Enhanced executor that uses memory for decision-making"""
    
    def __init__(self, memory_system: AgentMemorySystem):
        self.memory = memory_system
        self.current_task_id = None
        self.current_scene = None
        self.current_goal = None
        self.current_instruction = ""
        self.task_start_time = None
        self.executed_actions = []
        self.objects_interacted = set()
    
    def start_task(self, task_id: str, scene: str, goal: str, instruction: str = ""):
        """Initialize task tracking"""
        self.current_task_id = task_id
        self.current_scene = scene
        self.current_goal = goal
        self.current_instruction = instruction
        self.task_start_time = time.time()
        self.executed_actions = []
        self.objects_interacted = set()
    
    def record_action(self, action_dict: Dict):
        """Record action execution"""
        self.executed_actions.append(action_dict)
        
        # Track objects involved
        if 'objectType' in action_dict:
            self.objects_interacted.add(action_dict['objectType'])
        if 'target' in action_dict:
            self.objects_interacted.add(action_dict['target'])
    
    def complete_task(self, success: bool):
        """Record task completion in memory"""
        if not self.current_task_id:
            return
        
        duration = time.time() - self.task_start_time
        
        # Estimate difficulty (0.0-1.0)
        difficulty = min(len(self.executed_actions) / 20.0, 1.0)
        
        # Record in memory system (failed tasks are intentionally not persisted).
        self.memory.record_task_completion(
            task_id=self.current_task_id,
            scene=self.current_scene,
            goal=self.current_goal,
            actions=self.executed_actions,
            success=success,
            duration=duration,
            objects_involved=list(self.objects_interacted),
            difficulty=difficulty,
            instruction=self.current_instruction,
        )
        
        # Store scene data
        # Note: You'll need to get actual objects from controller
        if success:
            self.memory.scene_memory.record_scene_visit(
                scene=self.current_scene,
                scene_type="kitchen",  # Would come from context
                objects=list(self.objects_interacted),
                avg_task_success=1.0,
                time_spent=duration
            )
        
        # Reset task state
        self.current_task_id = None
    
    def get_memory_insights(self) -> Dict:
        """Get memory insights for current task"""
        if not self.current_goal or not self.current_scene:
            return {}
        
        return self.memory.get_task_insights(self.current_goal, self.current_scene)


class MemoryPromptBuilder:
    """Build prompts enhanced with memory context"""
    
    def __init__(self, memory_system: AgentMemorySystem):
        self.memory = memory_system
        self._prompt_cache: Dict[Tuple[str, str, str, str, str], str] = {}
    
    def build_planning_prompt(self, instruction: str, scene: str, goal: str, available_objects: List[str]) -> str:
        """Build memory-enhanced planning prompt"""
        insights = self.memory.get_task_insights(goal, scene)
        intermediate_tasks = self.memory.suggest_intermediate_tasks(goal, scene, limit=6)
        
        # Format success rate
        success_rate, attempts = insights.get("success_rate", (0.5, 0))
        
        prompt_parts = [
            f"Task: {instruction}",
            f"Scene: {scene}",
            f"Goal: {goal}",
            f"Past success rate: {success_rate:.1%} ({attempts} attempts)",
            ""
        ]
        
        # Add known procedure if available
        procedure = insights.get("known_procedure")
        if procedure:
            prompt_parts.append("KNOWN SUCCESSFUL PROCEDURE:")
            for i, step in enumerate(procedure["steps"], 1):
                prompt_parts.append(f"{i}. {step.get('action')} {step.get('objectType', '')} {step.get('target', '')}".strip())
            prompt_parts.append("")

        # Cross-scenario fallback procedure for unseen/rare goals.
        generalized_procedure = insights.get("generalized_procedure")
        if not procedure and generalized_procedure:
            sim = generalized_procedure.get("similarity", 0.0)
            prompt_parts.append(f"GENERALIZED PROCEDURE FROM SIMILAR GOAL (similarity={sim:.2f}):")
            for i, step in enumerate(generalized_procedure.get("steps", []), 1):
                prompt_parts.append(f"{i}. {step.get('action')} {step.get('objectType', '')} {step.get('target', '')}".strip())
            prompt_parts.append("")

        if intermediate_tasks:
            prompt_parts.append("RECOMMENDED INTERMEDIATE SUBTASKS (from successful memory):")
            for i, item in enumerate(intermediate_tasks, 1):
                prompt_parts.append(f"{i}. {item}")
            prompt_parts.append("")
        
        # Add similar episodes summary
        episodes = insights.get("similar_episodes", [])
        if episodes:
            prompt_parts.append("RECENT SIMILAR ATTEMPTS:")
            for ep in episodes[:3]:
                status = "SUCCESS" if ep.get("success") else "FAILURE"
                prompt_parts.append(f"- {status} in {ep.get('duration', 0):.1f}s")
            prompt_parts.append("")

        generalized_episodes = insights.get("generalized_episodes", [])
        if generalized_episodes:
            prompt_parts.append("RELATED SUCCESSFUL EXPERIENCES (cross-scenario):")
            for ep in generalized_episodes[:3]:
                prompt_parts.append(
                    f"- Goal='{ep.get('goal')}' scene={ep.get('scene')} similarity={ep.get('similarity', 0):.2f}"
                )
            prompt_parts.append("")

        # Add scene memory
        scene_mem = insights.get("scene_memory")
        if scene_mem:
            prompt_parts.append(f"SCENE MEMORY: visited {scene_mem.get('visited_count', 0)} times")
            objects = scene_mem.get("objects", [])
            if objects:
                prompt_parts.append("Objects interacted before: " + ", ".join(str(obj) for obj in objects[:30] if obj is not None))
            prompt_parts.append("")
        
        prompt_parts.append("AVAILABLE OBJECT TYPES:")
        prompt_parts.append(", ".join(str(obj) for obj in sorted(available_objects)[:80] if obj is not None))
        
        return "\n".join(prompt_parts)

    def build_structured_planning_context(self,
                                          instruction: str,
                                          scene: str,
                                          goal: str,
                                          available_objects: List[str],
                                          scene_state: Optional[Dict[str, Any]] = None,
                                          last_action_outcome: Optional[Dict[str, Any]] = None,
                                          session_cache_context: Optional[Dict] = None,
                                          failed_plan_context: Optional[Dict] = None,
                                          strategy_hints: Optional[Dict] = None) -> str:
        """Minimal Memory Prompt Builder: working state + bounded relevant recall."""
        scene_state = scene_state or {}
        last_action_outcome = last_action_outcome or {}
        strategy_hints = strategy_hints or {}
        session_cache_context = session_cache_context or {}
        failed_plan_context = failed_plan_context or {}

        query = self._build_retrieval_query(instruction, goal, scene, scene_state, last_action_outcome)
        cache_key = self._cache_key(scene, goal, query, scene_state, last_action_outcome)
        cached = self._prompt_cache.get(cache_key)
        if cached:
            return cached

        state_summary = self._build_state_summary(
            instruction=instruction,
            scene=scene,
            goal=goal,
            available_objects=available_objects,
            scene_state=scene_state,
            last_action_outcome=last_action_outcome,
        )
        facts = self._retrieve_atomic_facts(
            query=query,
            scene=scene,
            goal=goal,
            strategy_hints=strategy_hints,
            last_action_outcome=last_action_outcome,
        )
        context = self._assemble_minimal_context(
            state_summary=state_summary,
            facts=facts,
            session_cache_context=session_cache_context,
            failed_plan_context=failed_plan_context,
            strategy_hints=strategy_hints,
            token_budget=950,
        )
        self._prompt_cache[cache_key] = context
        if len(self._prompt_cache) > 48:
            oldest_key = next(iter(self._prompt_cache))
            self._prompt_cache.pop(oldest_key, None)
        return context

    def _cache_key(self,
                   scene: str,
                   goal: str,
                   query: Dict[str, Any],
                   scene_state: Dict[str, Any],
                   last_action_outcome: Dict[str, Any]) -> Tuple[str, str, str, str, str]:
        held = str(scene_state.get("held_object") or "")
        open_sig = ",".join(sorted(scene_state.get("open_containers", [])[:4]))
        err_sig = str(last_action_outcome.get("error") or last_action_outcome.get("message") or "")[:120]
        query_sig = json.dumps(query, sort_keys=True, ensure_ascii=True)
        return scene, goal, held, open_sig, query_sig + err_sig

    def _build_retrieval_query(self,
                               instruction: str,
                               goal: str,
                               scene: str,
                               scene_state: Dict[str, Any],
                               last_action_outcome: Dict[str, Any]) -> Dict[str, Any]:
        text = f"{instruction} {goal}".lower()
        tokens = re.findall(r"[a-z0-9]+", text)
        stop = {
            "the", "a", "an", "to", "in", "on", "at", "from", "and", "or", "of", "for",
            "me", "please", "can", "you", "do", "it", "this", "that", "item", "object"
        }
        entities = []
        for obj in (scene_state.get("visible_objects", []) or []) + (scene_state.get("inventory", []) or []):
            obj_name = str(obj or "")
            if obj_name and obj_name.lower() in text and obj_name not in entities:
                entities.append(obj_name)

        if scene_state.get("held_object") and str(scene_state["held_object"]).lower() in text:
            if scene_state["held_object"] not in entities:
                entities.append(str(scene_state["held_object"]))

        verbs = []
        verb_map = {
            "pickup": {"pick", "pickup", "take", "get", "grab", "bring"},
            "open": {"open"},
            "close": {"close", "shut"},
            "put": {"put", "place", "drop", "stow"},
            "toggle_on": {"turn", "switch", "enable"},
            "clean": {"clean", "wipe", "wash"},
            "slice": {"slice", "cut"},
        }
        for label, candidates in verb_map.items():
            if any(token in candidates for token in tokens):
                verbs.append(label)

        constraints = ["ONE_HAND", "AVOID_TRASH_STOW"]
        if str(last_action_outcome.get("message") or "").strip():
            msg = str(last_action_outcome.get("message") or "").lower()
            if "hand" in msg or "holding" in msg:
                constraints.append("INVENTORY_CONFLICT")
            if "visibility" in msg or "cannot see" in msg:
                constraints.append("VISIBILITY_RETRY")
            if "navigate" in msg or "reach" in msg:
                constraints.append("NAVIGATION_RETRY")

        return {
            "scene": scene,
            "entities": entities[:6],
            "verbs": verbs[:4],
            "constraints": constraints,
            "keywords": [t for t in tokens if t not in stop][:12],
        }

    def _build_state_summary(self,
                             instruction: str,
                             scene: str,
                             goal: str,
                             available_objects: List[str],
                             scene_state: Dict[str, Any],
                             last_action_outcome: Dict[str, Any]) -> List[str]:
        inventory = scene_state.get("inventory", []) or []
        open_containers = scene_state.get("open_containers", []) or []
        visible_objects = scene_state.get("visible_objects", []) or []
        held_object = scene_state.get("held_object")
        last_msg = str(last_action_outcome.get("message") or "").strip()
        last_err = str(last_action_outcome.get("error") or "").strip()

        return [
            f"Task: {instruction}",
            f"Scene: {scene}",
            f"Goal: {goal}",
            f"Inventory: {inventory[:3] if inventory else []}",
            f"Held object: {held_object or 'none'}",
            f"Open containers: {open_containers[:5] if open_containers else []}",
            f"Visible sample: {visible_objects[:8] if visible_objects else []}",
            f"Available object types: {sorted([str(o) for o in available_objects if o is not None])[:20]}",
            "Constraints: ONE_HAND; never stow items in GarbageCan/TrashCan; prefer stable receptacles",
            f"Last outcome: success={bool(last_action_outcome.get('success', True))}; "
            f"message={last_msg[:120] or '-'}; error={last_err[:120] or '-'}",
        ]

    def _retrieve_atomic_facts(self,
                               query: Dict[str, Any],
                               scene: str,
                               goal: str,
                               strategy_hints: Dict[str, Any],
                               last_action_outcome: Dict[str, Any]) -> List[str]:
        insights = self.memory.get_task_insights(goal, scene)
        facts_with_scores: List[Tuple[float, str, str]] = []
        now = time.time()

        for pref in self.memory.get_preference_rules(limit=6):
            score = self._score_fact(query, pref, item_type="preference", timestamp=now, success=True)
            facts_with_scores.append((score, f"Rule: {pref}", "preference"))

        for rule in strategy_hints.get("strategic_rules", [])[:4]:
            score = self._score_fact(query, rule, item_type="rule", timestamp=now, success=True)
            facts_with_scores.append((score, f"Rule: {rule}", "rule"))

        procedure = insights.get("known_procedure") or insights.get("generalized_procedure")
        if procedure and isinstance(procedure, dict):
            steps = procedure.get("steps", [])[:4]
            if steps:
                compact = " -> ".join(
                    " ".join(x for x in [str(s.get("action", "")), str(s.get("objectType", "")), str(s.get("target", ""))] if x).strip()
                    for s in steps
                )
                score = self._score_fact(query, compact, item_type="procedure", timestamp=now, success=True)
                facts_with_scores.append((score, f"Known successful template: {compact}", "procedure"))

        for ep in (insights.get("similar_episodes", []) or [])[:4]:
            ep_objects = [str(obj) for obj in (ep.get("objects") or [])[:4] if obj is not None]
            text = (
                f"Recent success for {ep.get('goal')} used {ep.get('steps', 0)} steps "
                f"with objects {', '.join(ep_objects) if ep_objects else '-'}"
            )
            score = self._score_fact(
                query,
                text,
                item_type="episodic",
                timestamp=now - float(ep.get("age_seconds", 0)),
                success=bool(ep.get("success", True)),
            )
            facts_with_scores.append((score, text, "episodic"))

        error_text = str(last_action_outcome.get("error") or last_action_outcome.get("message") or "").lower()
        for fp in strategy_hints.get("recent_failed_plans", [])[:4]:
            reason = str(fp.get("reason") or "").strip()
            if error_text and reason and not any(tok in reason.lower() for tok in error_text.split()[:6]):
                continue
            steps = fp.get("steps") or []
            compact_steps = " -> ".join(
                " ".join(x for x in [str(s.get("action", "")), str(s.get("objectType", "")), str(s.get("target", ""))] if x).strip()
                for s in steps[:3] if isinstance(s, dict)
            )
            text = f"Avoid failed pattern: {reason[:90]}" + (f" | steps: {compact_steps}" if compact_steps else "")
            score = self._score_fact(query, text, item_type="failure", timestamp=now, success=False)
            facts_with_scores.append((score, text, "failure"))

        type_limits = {"preference": 3, "rule": 3, "procedure": 1, "episodic": 2, "failure": 2}
        selected: List[str] = []
        counts: Dict[str, int] = {}
        for _, fact, fact_type in sorted(facts_with_scores, key=lambda x: x[0], reverse=True):
            if counts.get(fact_type, 0) >= type_limits.get(fact_type, 1):
                continue
            if fact in selected:
                continue
            counts[fact_type] = counts.get(fact_type, 0) + 1
            selected.append(fact)
        return selected

    def _score_fact(self,
                    query: Dict[str, Any],
                    text: str,
                    item_type: str,
                    timestamp: float,
                    success: bool) -> float:
        q_tokens = {str(x).lower() for x in (query.get("entities", []) + query.get("verbs", []) + query.get("keywords", []))}
        t_tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
        overlap = (len(q_tokens & t_tokens) / max(1, len(q_tokens))) if q_tokens else 0.0
        age_days = max(0.0, (time.time() - float(timestamp)) / 86400.0)
        recency = 1.0 / (1.0 + age_days)
        success_boost = 1.0 if success else 0.3
        stability_map = {"preference": 1.0, "rule": 0.95, "procedure": 0.9, "episodic": 0.7, "failure": 0.8}
        stability = stability_map.get(item_type, 0.5)
        return 0.45 * overlap + 0.25 * recency + 0.20 * success_boost + 0.10 * stability

    def _assemble_minimal_context(self,
                                  state_summary: List[str],
                                  facts: List[str],
                                  session_cache_context: Dict[str, Any],
                                  failed_plan_context: Dict[str, Any],
                                  strategy_hints: Dict[str, Any],
                                  token_budget: int = 950) -> str:
        lines = ["WORKING STATE:"]
        lines.extend(f"- {line}" for line in state_summary[:10])
        lines.append("")
        lines.append("RELEVANT RECALL:")

        current_tokens = self._approx_tokens("\n".join(lines))
        kept_facts: List[str] = []
        for fact in facts:
            add_cost = self._approx_tokens(f"- {fact}\n")
            if current_tokens + add_cost > token_budget:
                continue
            kept_facts.append(fact)
            current_tokens += add_cost

        if not kept_facts:
            kept_facts.append("No high-confidence recall facts found; plan from current state only.")

        lines.extend(f"- {fact}" for fact in kept_facts)

        preferred = (strategy_hints or {}).get("preferred_success_plan") or {}
        preferred_steps = preferred.get("steps") if isinstance(preferred, dict) else None
        if preferred_steps and current_tokens < token_budget:
            compact = " -> ".join(
                " ".join(x for x in [str(s.get("action", "")), str(s.get("objectType", "")), str(s.get("target", ""))] if x).strip()
                for s in preferred_steps[:4] if isinstance(s, dict)
            )
            if compact:
                lines.append("")
                lines.append(f"PLAN CACHE HINT: reuse known-success pattern if still valid: {compact}")

        last_failed = (failed_plan_context or {}).get("recent_failed_plans", [])[:1]
        if last_failed and current_tokens < token_budget:
            reason = str(last_failed[0].get("reason") or "").strip()
            if reason:
                lines.append(f"LAST MATCHING FAILURE: {reason[:140]}")

        if session_cache_context:
            hint = json.dumps(session_cache_context, ensure_ascii=True)[:220]
            lines.append(f"SESSION HINT: {hint}")

        return "\n".join(lines)

    def _approx_tokens(self, text: str) -> int:
        return max(1, int(len(text.split()) * 1.3))


class MemoryAnalyzer:
    """Analyze memory performance and patterns"""
    
    def __init__(self, memory_system: AgentMemorySystem):
        self.memory = memory_system
    
    def analyze_performance(self) -> Dict:
        """Analyze overall performance metrics"""
        return {"status": "ok"}


class MemoryReporter:
    """Generate reports about memory usage"""
    
    def __init__(self, memory_system: AgentMemorySystem):
        self.memory = memory_system
    
    def print_memory_summary(self):
        """Print current memory summary"""
        self.memory.print_memory_summary()
    
    def export_memory_report(self, filename: str = "memory_report.json"):
        """Export detailed memory report"""
        report = self.memory.generate_memory_report()
        
        with open(filename, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"📊 Memory report exported to {filename}")
        return report


class MemoryAnalyzer:
    """Analyze memory performance and patterns"""
    
    def __init__(self, memory_system: AgentMemorySystem):
        self.memory = memory_system
    
    def analyze_performance(self) -> Dict:
        """Analyze overall performance metrics"""
        try:
            stats = self.memory.get_memory_stats()
            return {
                "status": "ok",
                "total_tasks": stats.get("total_tasks", 0),
                "success_rate": stats.get("success_rate", 0),
                "avg_duration": stats.get("avg_duration", 0)
            }
        except Exception as e:
            print(f"⚠️ Warning: Failed to analyze performance: {e}")
            return {"status": "error"}


class MemoryReporter:
    """Generate reports about memory usage"""
    
    def __init__(self, memory_system: AgentMemorySystem):
        self.memory = memory_system
    
    def print_memory_summary(self):
        """Print current memory summary"""
        try:
            self.memory.print_memory_summary()
        except Exception as e:
            print(f"⚠️ Warning: Failed to print memory summary: {e}")
    
    def export_memory_report(self, filename: str = "memory_report.json"):
        """Export detailed memory report"""
        try:
            report = self.memory.generate_memory_report()
            
            with open(filename, 'w') as f:
                json.dump(report, f, indent=2)
            
            print(f"📊 Memory report exported to {filename}")
            return report
        except Exception as e:
            print(f"⚠️ Warning: Failed to export memory report: {e}")
            return None
