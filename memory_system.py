"""
Local Memory System for AI2-THOR Agent
Inspired by OpenMemory architecture
Stores: Episodic, Semantic, and Procedural memory
"""

import json
import sqlite3
import time
import math
import re
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
from collections import defaultdict
import hashlib
from structured_memory import CanonicalMemoryEngine


class MemoryStore:
    """SQLite-based persistent memory store"""

    def __init__(self, db_path: str):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_database()

    def _init_database(self):
        """Initialize memory database schema with migration support"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Episodic memory: specific task events
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS episodic_memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id TEXT UNIQUE,
                timestamp REAL,
                scene TEXT,
                goal TEXT,
                actions TEXT,
                success BOOLEAN,
                duration REAL,
                objects_involved TEXT,
                difficulty REAL,
                importance_score REAL,
                access_count INTEGER DEFAULT 0,
                last_accessed REAL,
                created_at REAL,
                FOREIGN KEY(task_id) REFERENCES tasks(task_id)
            )
        """)

        # Semantic memory: general knowledge
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS semantic_memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fact_id TEXT UNIQUE,
                content TEXT,
                category TEXT,
                confidence REAL,
                source_task_id TEXT,
                created_at REAL
            )
        """)

        # Procedural memory: learned procedures
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS procedural_memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                procedure_id TEXT UNIQUE,
                goal TEXT,
                steps TEXT,
                success_rate REAL,
                avg_duration REAL,
                usage_count INTEGER DEFAULT 0,
                last_used REAL,
                created_at REAL
            )
        """)
        
        # Migration: ensure all required columns exist
        try:
            cursor.execute("SELECT usage_count FROM procedural_memories LIMIT 1")
        except sqlite3.OperationalError:
            try:
                cursor.execute("ALTER TABLE procedural_memories ADD COLUMN usage_count INTEGER DEFAULT 0")
            except sqlite3.OperationalError:
                pass  # Column already exists or table is new

        # Object knowledge: information about objects
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS object_knowledge (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                object_type TEXT,
                properties TEXT,
                typical_locations TEXT,
                interaction_patterns TEXT,
                confidence REAL,
                last_updated REAL
            )
        """)

        # Scene knowledge: information about scenes
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS scene_knowledge (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                scene TEXT UNIQUE,
                scene_type TEXT,
                common_objects TEXT,
                layout_hints TEXT,
                visited_count INTEGER DEFAULT 0,
                avg_success_rate REAL,
                last_visited REAL
            )
        """)

        # Task logs
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS tasks (
                task_id TEXT PRIMARY KEY,
                instruction TEXT,
                goal_type TEXT,
                scene TEXT,
                created_at REAL
            )
        """)

        # Planner / method reliability tracking (to reduce repeated failures)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS planner_method_stats (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                method TEXT,
                goal TEXT,
                scene TEXT,
                attempts INTEGER DEFAULT 0,
                successes INTEGER DEFAULT 0,
                failures INTEGER DEFAULT 0,
                consecutive_failures INTEGER DEFAULT 0,
                last_error TEXT,
                last_attempt REAL,
                last_success REAL,
                last_failure REAL,
                cooldown_until REAL DEFAULT 0,
                UNIQUE(method, goal, scene)
            )
        """)

        # Lightweight feedback logs for policy/routing adaptation
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS interaction_feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL,
                scene TEXT,
                user_message TEXT,
                chosen_mode TEXT,
                plan_summary TEXT,
                outcome_success INTEGER,
                feedback_value INTEGER,
                feedback_reason TEXT
            )
        """)

        # Learned user preference rules (no training loop required)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS preference_rules (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                rule_key TEXT UNIQUE,
                rule_text TEXT,
                strength REAL DEFAULT 0.0,
                updates INTEGER DEFAULT 0,
                last_updated REAL
            )
        """)

        # Failed plan memory (persistent): keep step-level failed plans to avoid repeats.
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS failed_task_plans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL,
                scene TEXT,
                instruction TEXT,
                goal TEXT,
                plan_signature TEXT,
                plan_steps TEXT,
                failure_reason TEXT
            )
        """)

        # Successful plan memory (persistent): reuse best-known sequence for same task context.
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS successful_task_plans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL,
                scene TEXT,
                instruction TEXT,
                goal TEXT,
                plan_signature TEXT,
                plan_steps TEXT,
                duration REAL DEFAULT 0.0
            )
        """)

        # Create indices for faster queries
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_episodic_timestamp ON episodic_memories(timestamp DESC)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_episodic_importance ON episodic_memories(importance_score DESC)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_semantic_category ON semantic_memories(category)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_object_type ON object_knowledge(object_type)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_scene ON scene_knowledge(scene)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_method_stats ON planner_method_stats(method, goal, scene)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_feedback_time ON interaction_feedback(timestamp DESC)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_pref_strength ON preference_rules(strength DESC, last_updated DESC)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_failed_plan_lookup ON failed_task_plans(scene, goal, instruction, timestamp DESC)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_failed_plan_sig ON failed_task_plans(plan_signature, timestamp DESC)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_success_plan_lookup ON successful_task_plans(scene, goal, instruction, timestamp DESC)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_success_plan_sig ON successful_task_plans(plan_signature, timestamp DESC)")

        conn.commit()
        conn.close()

    def get_connection(self):
        """Get database connection"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn


class ForgetfulnessEngine:
    """Implements forgetting mechanisms"""

    def __init__(self, decay_rate: float = 0.1):
        self.decay_rate = decay_rate

    def compute_importance_score(self, success: bool, duration: float, difficulty: float, objects_count: int) -> float:
        """Compute importance score for an episode"""
        base = 0.5
        if success:
            base += 0.2
        base += min(difficulty, 1.0) * 0.2
        base += min(objects_count / 10.0, 1.0) * 0.1
        base -= min(duration / 300.0, 1.0) * 0.1
        return max(0.0, min(1.0, base))

    def compute_decay_factor(self, age_seconds: float) -> float:
        """Compute exponential decay factor based on age"""
        return math.exp(-self.decay_rate * (age_seconds / 86400.0))


class EpisodicMemory:
    """Stores and retrieves specific task episodes"""

    def __init__(self, store: MemoryStore):
        self.store = store
        self.forgetfulness = ForgetfulnessEngine()

    def add_episode(self,
                    task_id: str,
                    scene: str,
                    goal: str,
                    actions: List[Dict],
                    success: bool,
                    duration: float,
                    objects_involved: List[str],
                    difficulty: float = 0.5):
        """Add a new episodic memory"""
        conn = self.store.get_connection()
        cursor = conn.cursor()

        now = time.time()
        normalized_objects = sorted({str(obj) for obj in objects_involved if obj is not None})
        importance = self.forgetfulness.compute_importance_score(
            success=success,
            duration=duration,
            difficulty=difficulty,
            objects_count=len(normalized_objects)
        )

        cursor.execute("""
            INSERT OR REPLACE INTO episodic_memories
            (task_id, timestamp, scene, goal, actions, success, duration, objects_involved,
             difficulty, importance_score, access_count, last_accessed, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            task_id,
            now,
            scene,
            goal,
            json.dumps(actions),
            int(success),
            float(duration),
            json.dumps(normalized_objects),
            float(difficulty),
            float(importance),
            0,
            now,
            now
        ))

        cursor.execute("""
            DELETE FROM episodic_memories
            WHERE id NOT IN (
                SELECT id
                FROM episodic_memories
                WHERE scene = ? AND goal = ? AND objects_involved = ?
                ORDER BY importance_score DESC, timestamp DESC
                LIMIT 3
            )
            AND scene = ? AND goal = ? AND objects_involved = ?
        """, (
            scene, goal, json.dumps(normalized_objects),
            scene, goal, json.dumps(normalized_objects),
        ))

        conn.commit()
        conn.close()

    def retrieve_similar_episodes(self, goal: str, scene: str, limit: int = 5) -> List[Dict]:
        """Retrieve similar episodes based on goal and scene"""
        conn = self.store.get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT * FROM episodic_memories
            WHERE goal = ? AND scene = ?
            ORDER BY importance_score DESC, timestamp DESC
            LIMIT ?
        """, (goal, scene, limit))

        rows = cursor.fetchall()

        now = time.time()
        episodes = []
        for r in rows:
            actions = json.loads(r["actions"]) if r["actions"] else []
            objs = json.loads(r["objects_involved"]) if r["objects_involved"] else []
            age = now - float(r["timestamp"] or now)
            episodes.append({
                "task_id": r["task_id"],
                "scene": r["scene"],
                "goal": r["goal"],
                "actions": actions,
                "success": bool(r["success"]),
                "duration": float(r["duration"] or 0),
                "objects": objs,
                "steps": len(actions),
                "success_rate": 1.0 if bool(r["success"]) else 0.0,
                "age_seconds": age
            })

        # Update access stats
        if rows:
            ids = [r["id"] for r in rows]
            cursor.execute(f"""
                UPDATE episodic_memories
                SET access_count = access_count + 1,
                    last_accessed = ?
                WHERE id IN ({",".join(["?"] * len(ids))})
            """, [now] + ids)
            conn.commit()

        conn.close()
        return episodes

    def get_success_rate(self, goal: str, scene: str) -> Tuple[float, int]:
        """Compute success rate for goal in a scene"""
        conn = self.store.get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            SELECT COUNT(*) as total,
                   SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END) as success_count
            FROM episodic_memories
            WHERE goal = ? AND scene = ?
        """, (goal, scene))

        r = cursor.fetchone()
        conn.close()

        total = int(r["total"] or 0)
        succ = int(r["success_count"] or 0)
        if total == 0:
            return (0.5, 0)
        return (succ / total, total)

    def cleanup_old_memories(self, max_keep: int = 500):
        """Prune episodic memories by importance + recency"""
        conn = self.store.get_connection()
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) as cnt FROM episodic_memories")
        cnt = int(cursor.fetchone()["cnt"] or 0)

        if cnt <= max_keep:
            conn.close()
            return

        # Keep top by importance + recency
        cursor.execute("""
            DELETE FROM episodic_memories
            WHERE id NOT IN (
                SELECT id FROM episodic_memories
                ORDER BY importance_score DESC, timestamp DESC
                LIMIT ?
            )
        """, (max_keep,))

        conn.commit()
        conn.close()


class SemanticMemory:
    """Stores general knowledge facts"""

    def __init__(self, store: MemoryStore):
        self.store = store

    def add_fact(self, category: str, content: str, confidence: float = 0.8, source_task_id: str = ""):
        conn = self.store.get_connection()
        cursor = conn.cursor()

        fact_id = hashlib.md5(f"{category}:{content}".encode("utf-8")).hexdigest()
        now = time.time()

        cursor.execute("""
            INSERT OR REPLACE INTO semantic_memories
            (fact_id, content, category, confidence, source_task_id, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (fact_id, content, category, float(confidence), source_task_id, now))

        conn.commit()
        conn.close()


class ProceduralMemory:
    """Stores learned procedures for goals"""

    def __init__(self, store: MemoryStore):
        self.store = store

    def add_procedure(self, goal: str, steps: List[Dict], success_rate: float, avg_duration: float):
        conn = self.store.get_connection()
        cursor = conn.cursor()

        procedure_id = hashlib.md5(f"{goal}:{json.dumps(steps, sort_keys=True)}".encode("utf-8")).hexdigest()
        now = time.time()

        try:
            cursor.execute("""
                INSERT OR REPLACE INTO procedural_memories
                (procedure_id, goal, steps, success_rate, avg_duration, usage_count, last_used, created_at)
                VALUES (?, ?, ?, ?, ?, COALESCE((SELECT usage_count FROM procedural_memories WHERE procedure_id = ?), 0), ?, ?)
            """, (procedure_id, goal, json.dumps(steps), float(success_rate), float(avg_duration), procedure_id, now, now))
        except sqlite3.OperationalError:
            # Fallback without usage_count column
            try:
                cursor.execute("""
                    INSERT OR REPLACE INTO procedural_memories
                    (procedure_id, goal, steps, success_rate, avg_duration, last_used, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (procedure_id, goal, json.dumps(steps), float(success_rate), float(avg_duration), now, now))
            except sqlite3.OperationalError:
                pass  # Silently fail

        conn.commit()
        conn.close()

    def retrieve_procedure(self, goal: str) -> Optional[Dict]:
        conn = self.store.get_connection()
        cursor = conn.cursor()

        try:
            cursor.execute("""
                SELECT * FROM procedural_memories
                WHERE goal = ?
                ORDER BY success_rate DESC, COALESCE(usage_count, 0) DESC, last_used DESC
                LIMIT 1
            """, (goal,))
        except sqlite3.OperationalError:
            # Fallback if usage_count doesn't exist
            try:
                cursor.execute("""
                    SELECT * FROM procedural_memories
                    WHERE goal = ?
                    ORDER BY success_rate DESC, last_used DESC
                    LIMIT 1
                """, (goal,))
            except sqlite3.OperationalError:
                conn.close()
                return None

        row = cursor.fetchone()
        if not row:
            conn.close()
            return None

        # Update usage stats (with error handling)
        try:
            cursor.execute("""
                UPDATE procedural_memories
                SET usage_count = COALESCE(usage_count, 0) + 1,
                    last_used = ?
                WHERE id = ?
            """, (time.time(), row["id"]))
        except sqlite3.OperationalError:
            # Column might not exist yet, just update last_used
            try:
                cursor.execute("""
                    UPDATE procedural_memories
                    SET last_used = ?
                    WHERE id = ?
                """, (time.time(), row["id"]))
            except sqlite3.OperationalError:
                pass  # Silently fail
        
        conn.commit()

        procedure = {
            "procedure_id": row["procedure_id"],
            "goal": row["goal"],
            "steps": json.loads(row["steps"]) if row["steps"] else [],
            "success_rate": float(row["success_rate"] or 0),
            "avg_duration": float(row["avg_duration"] or 0)
        }
        conn.close()
        return procedure


class ObjectKnowledge:
    """Stores knowledge about object types"""

    def __init__(self, store: MemoryStore):
        self.store = store


class SceneMemory:
    """Tracks scene-level knowledge"""

    def __init__(self, store: MemoryStore):
        self.store = store

    def record_scene_visit(self, scene: str, scene_type: str, objects: List[str], avg_task_success: float, time_spent: float):
        conn = self.store.get_connection()
        cursor = conn.cursor()

        now = time.time()

        cursor.execute("""
            INSERT OR REPLACE INTO scene_knowledge
            (scene, scene_type, common_objects, layout_hints, visited_count, avg_success_rate, last_visited)
            VALUES (
                ?,
                ?,
                ?,
                COALESCE((SELECT layout_hints FROM scene_knowledge WHERE scene = ?), ""),
                COALESCE((SELECT visited_count FROM scene_knowledge WHERE scene = ?), 0) + 1,
                ?,
                ?
            )
        """, (
            scene,
            scene_type,
            json.dumps(objects),
            scene,
            scene,
            float(avg_task_success),
            now
        ))

        conn.commit()
        conn.close()

    def get_scene_memory(self, scene: str) -> Optional[Dict]:
        conn = self.store.get_connection()
        cursor = conn.cursor()

        cursor.execute("SELECT * FROM scene_knowledge WHERE scene = ? LIMIT 1", (scene,))
        row = cursor.fetchone()
        conn.close()

        if not row:
            return None

        return {
            "scene": row["scene"],
            "scene_type": row["scene_type"],
            "objects": json.loads(row["common_objects"]) if row["common_objects"] else [],
            "visited_count": int(row["visited_count"] or 0),
            "avg_success_rate": float(row["avg_success_rate"] or 0),
            "last_visited": row["last_visited"]
        }


class AgentMemorySystem:
    """Unified agent memory system combining all memory types"""

    def __init__(self, memory_path: str = "memory"):
        self.memory_store = MemoryStore(f"{memory_path}/agent_memory.db")
        self.structured = CanonicalMemoryEngine(self.memory_store, procedural_limit=50)
        self.episodic = EpisodicMemory(self.memory_store)
        self.semantic = SemanticMemory(self.memory_store)
        self.procedural = ProceduralMemory(self.memory_store)
        self.object_knowledge = ObjectKnowledge(self.memory_store)
        self.scene_memory = SceneMemory(self.memory_store)
        self.forgetfulness = ForgetfulnessEngine()
        self._purge_failed_episodes()

    def _purge_failed_episodes(self):
        """Remove failed episodes so memory guidance uses successful history only."""
        conn = self.memory_store.get_connection()
        cur = conn.cursor()
        cur.execute("DELETE FROM episodic_memories WHERE success = 0")
        conn.commit()
        conn.close()

    # ------------------------
    # Planner / method control
    # ------------------------
    def record_planner_outcome(self,
                               method: str,
                               goal: str,
                               scene: str,
                               success: bool,
                               error: str = ""):
        """Track whether a planning method produced a usable output.

        Used to reduce use of methods that repeatedly fail (e.g., LLM 502/401, invalid JSON).
        """
        conn = self.memory_store.get_connection()
        cur = conn.cursor()

        # Ensure row exists
        cur.execute("""
            INSERT OR IGNORE INTO planner_method_stats(method, goal, scene)
            VALUES (?, ?, ?)
        """, (method, goal, scene))

        row = cur.execute("""
            SELECT attempts, successes, failures, consecutive_failures, cooldown_until
            FROM planner_method_stats
            WHERE method = ? AND goal = ? AND scene = ?
        """, (method, goal, scene)).fetchone()

        attempts = int(row["attempts"] or 0) + 1
        successes = int(row["successes"] or 0) + (1 if success else 0)
        failures = int(row["failures"] or 0) + (0 if success else 1)
        consec = 0 if success else int(row["consecutive_failures"] or 0) + 1

        now = time.time()

        # Cooldown policy:
        # - 2 consecutive failures => 2 minutes cooldown
        # - 3+ consecutive failures => 10 minutes cooldown
        cooldown_until = float(row["cooldown_until"] or 0)
        if not success:
            if consec >= 3:
                cooldown_until = max(cooldown_until, now + 10 * 60)
            elif consec == 2:
                cooldown_until = max(cooldown_until, now + 2 * 60)

        cur.execute("""
            UPDATE planner_method_stats
            SET attempts = ?,
                successes = ?,
                failures = ?,
                consecutive_failures = ?,
                last_error = ?,
                last_attempt = ?,
                last_success = CASE WHEN ? THEN ? ELSE last_success END,
                last_failure = CASE WHEN ? THEN ? ELSE last_failure END,
                cooldown_until = ?
            WHERE method = ? AND goal = ? AND scene = ?
        """, (
            attempts,
            successes,
            failures,
            consec,
            (error[:500] if error else None),
            now,
            1 if success else 0, now,
            0 if success else 1, now,
            cooldown_until,
            method, goal, scene
        ))

        conn.commit()
        conn.close()

    def should_use_planner_method(self, method: str, goal: str, scene: str) -> bool:
        """Return False if a method is in cooldown for (goal, scene)."""
        conn = self.memory_store.get_connection()
        cur = conn.cursor()
        row = cur.execute("""
            SELECT cooldown_until
            FROM planner_method_stats
            WHERE method = ? AND goal = ? AND scene = ?
        """, (method, goal, scene)).fetchone()
        conn.close()

        if not row:
            return True

        cooldown_until = float(row["cooldown_until"] or 0)
        return time.time() >= cooldown_until

    def get_planner_method_stats(self, method: str, goal: str, scene: str) -> Dict[str, Any]:
        """Get reliability stats for a method in a given context."""
        conn = self.memory_store.get_connection()
        cur = conn.cursor()
        row = cur.execute("""
            SELECT attempts, successes, failures, consecutive_failures, last_error, cooldown_until,
                   last_attempt, last_success, last_failure
            FROM planner_method_stats
            WHERE method = ? AND goal = ? AND scene = ?
        """, (method, goal, scene)).fetchone()
        conn.close()

        if not row:
            return {
                "attempts": 0,
                "successes": 0,
                "failures": 0,
                "failure_rate": 0.0,
                "consecutive_failures": 0,
                "cooldown_until": 0.0,
                "last_error": None,
                "last_attempt": None,
                "last_success": None,
                "last_failure": None
            }

        attempts = int(row["attempts"] or 0)
        failures = int(row["failures"] or 0)
        fail_rate = (failures / attempts) if attempts else 0.0

        return {
            "attempts": attempts,
            "successes": int(row["successes"] or 0),
            "failures": failures,
            "failure_rate": fail_rate,
            "consecutive_failures": int(row["consecutive_failures"] or 0),
            "cooldown_until": float(row["cooldown_until"] or 0),
            "last_error": row["last_error"],
            "last_attempt": row["last_attempt"],
            "last_success": row["last_success"],
            "last_failure": row["last_failure"],
        }

    def record_task_completion(self,
                              task_id: str,
                              scene: str,
                              goal: str,
                              actions: List[Dict],
                              success: bool,
                              duration: float,
                              objects_involved: List[str],
                              difficulty: float = 0.5,
                              instruction: str = "",
                              error: str = ""):
        """Complete task recording workflow"""
        canonical_memories = self.structured.build_task_memories(
            task_id=task_id,
            scene=scene,
            goal=goal,
            actions=actions,
            success=success,
            duration=duration,
            objects_involved=objects_involved,
            difficulty=difficulty,
            instruction=instruction,
            error=error,
        )
        stored: List[Dict[str, Any]] = []
        for memory in canonical_memories:
            stored.append(self.structured.upsert_memory(memory, reason="task_completion"))

        if success:
            self.episodic.add_episode(
                task_id=task_id,
                scene=scene,
                goal=goal,
                actions=actions,
                success=success,
                duration=duration,
                objects_involved=objects_involved,
                difficulty=difficulty
            )
            self.semantic.add_fact(
                category="successful_strategy",
                content=f"Task '{goal}' in {scene} can be completed in {duration:.1f}s",
                confidence=0.9,
                source_task_id=task_id
            )
            if actions:
                self.procedural.add_procedure(
                    goal=goal,
                    steps=actions,
                    success_rate=1.0,
                    avg_duration=duration
                )

        episode_ids = [item["memory_id"] for item in stored if item.get("memory_type") == "episodic"]
        procedure_ids = [item["memory_id"] for item in stored if item.get("memory_type") == "procedural"]
        for episode_id in episode_ids:
            for procedure_id in procedure_ids:
                self.structured.add_memory_link(procedure_id, episode_id, "derived_from")

    def memory_add(self, memory: Dict[str, Any], reason: str = "manual_add") -> Dict[str, Any]:
        return self.structured.upsert_memory(memory, reason=reason)

    def memory_update(self, memory: Dict[str, Any], reason: str = "manual_update") -> Dict[str, Any]:
        return self.structured.upsert_memory(memory, reason=reason)

    def memory_upsert(self, memory: Dict[str, Any], reason: str = "manual_upsert") -> Dict[str, Any]:
        return self.structured.upsert_memory(memory, reason=reason)

    def memory_search(self,
                      query: str,
                      memory_types: Optional[List[str]] = None,
                      scene: str = "",
                      environment: str = "",
                      tags: Optional[List[str]] = None,
                      limit: int = 8,
                      max_tokens: int = 900) -> List[Dict[str, Any]]:
        return self.structured.search(
            query=query,
            memory_types=memory_types,
            scene=scene,
            environment=environment,
            tags=tags,
            limit=limit,
            max_tokens=max_tokens,
        )

    def memory_forget(self, query: str = "", memory_id: str = "") -> int:
        return self.structured.forget(query=query, memory_id=memory_id)

    def memory_consolidate(self) -> List[Dict[str, Any]]:
        return self.structured.consolidate()

    def memory_decay(self) -> None:
        self.structured.decay_memories()

    def reinforce_memories(self, memory_ids: List[str], helped: bool = True) -> None:
        self.structured.reinforce(memory_ids, helped=helped)

    def get_policy_memory_snippets(self, query: str, scene: str, limit: int = 8) -> List[str]:
        """Small policy-facing memory summary for routing decisions."""
        snippets: List[str] = []
        conn = self.memory_store.get_connection()
        cur = conn.cursor()

        pref_rows = cur.execute("""
            SELECT rule_text, strength
            FROM preference_rules
            ORDER BY strength DESC, last_updated DESC
            LIMIT ?
        """, (max(2, limit // 2),)).fetchall()
        for r in pref_rows:
            snippets.append(f"Preference ({float(r['strength'] or 0):.2f}): {r['rule_text']}")

        goal_tokens = sorted(self._goal_signature(query))
        like_pattern = "%" + (goal_tokens[0] if goal_tokens else "") + "%"
        fb_rows = cur.execute("""
            SELECT chosen_mode, feedback_value, feedback_reason, plan_summary
            FROM interaction_feedback
            WHERE scene = ?
              AND (user_message LIKE ? OR ? = '%')
            ORDER BY timestamp DESC
            LIMIT ?
        """, (scene, like_pattern, like_pattern, max(2, limit // 2))).fetchall()
        conn.close()

        for r in fb_rows:
            fb = int(r["feedback_value"] or 0)
            mark = "positive" if fb > 0 else ("negative" if fb < 0 else "neutral")
            reason = str(r["feedback_reason"] or "").strip()
            mode = str(r["chosen_mode"] or "")
            plan = str(r["plan_summary"] or "").strip()
            detail = f"Feedback {mark} for mode={mode}"
            if reason:
                detail += f" reason={reason}"
            if plan:
                detail += f" plan={plan[:120]}"
            snippets.append(detail)

        return snippets[:max(1, int(limit))]

    def get_structured_policy_packet(self,
                                     query: str,
                                     scene: str,
                                     last_action_outcome: Optional[Dict[str, Any]] = None,
                                     limit: int = 4) -> Dict[str, Any]:
        """
        Compact structured memory for policy LLM routing.
        Keeps only high-signal fields to reduce prompt noise.
        """
        conn = self.memory_store.get_connection()
        cur = conn.cursor()

        pref_rows = cur.execute("""
            SELECT rule_text, strength
            FROM preference_rules
            ORDER BY strength DESC, last_updated DESC
            LIMIT ?
        """, (max(1, int(limit)),)).fetchall()

        token = ""
        sig = sorted(self._goal_signature(query))
        if sig:
            token = sig[0]
        like_pattern = f"%{token}%" if token else "%"

        fb_rows = cur.execute("""
            SELECT chosen_mode, feedback_value, outcome_success
            FROM interaction_feedback
            WHERE scene = ?
              AND (user_message LIKE ? OR ? = '%')
            ORDER BY timestamp DESC
            LIMIT 20
        """, (scene, like_pattern, like_pattern)).fetchall()
        conn.close()

        mode_counts: Dict[str, int] = {}
        negative = 0
        positive = 0
        for r in fb_rows:
            mode = str(r["chosen_mode"] or "UNKNOWN")
            mode_counts[mode] = mode_counts.get(mode, 0) + 1
            val = int(r["feedback_value"] or 0)
            if val < 0:
                negative += 1
            elif val > 0:
                positive += 1

        preferences = [
            {
                "rule": str(r["rule_text"]),
                "strength": round(float(r["strength"] or 0.0), 3),
            }
            for r in pref_rows
        ]

        return {
            "scene": scene,
            "query_token": token,
            "mode_counts": mode_counts,
            "feedback_summary": {
                "positive": positive,
                "negative": negative,
                "sample_size": len(fb_rows),
            },
            "preferences": preferences,
            "last_action_outcome": last_action_outcome or {},
        }

    def _compute_plan_signature(self, plan: List[Dict[str, Any]]) -> str:
        normalized = []
        for step in (plan or []):
            if not isinstance(step, dict):
                continue
            normalized.append({
                "action": str(step.get("action", "")),
                "objectType": str(step.get("objectType", "")),
                "target": str(step.get("target", "")),
            })
        raw = json.dumps(normalized, sort_keys=True, ensure_ascii=True)
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def record_failed_plan(self,
                           scene: str,
                           instruction: str,
                           goal: str,
                           plan: List[Dict[str, Any]],
                           failure_reason: str = ""):
        """Persist failed plan steps for future avoidance."""
        if not plan:
            return
        signature = self._compute_plan_signature(plan)
        conn = self.memory_store.get_connection()
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO failed_task_plans(
                timestamp, scene, instruction, goal, plan_signature, plan_steps, failure_reason
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            time.time(),
            scene,
            instruction[:500],
            goal[:300],
            signature,
            json.dumps(plan, ensure_ascii=True),
            (failure_reason or "")[:500]
        ))
        conn.commit()
        conn.close()

    def get_failed_plan_advice(self,
                               scene: str,
                               instruction: str,
                               goal: str,
                               limit: int = 6) -> Dict[str, Any]:
        """Return compact failed-plan context so planner can avoid repeated bad sequences."""
        conn = self.memory_store.get_connection()
        cur = conn.cursor()
        rows = cur.execute("""
            SELECT plan_signature, plan_steps, failure_reason
            FROM failed_task_plans
            WHERE scene = ?
              AND goal = ?
              AND instruction = ?
            ORDER BY timestamp DESC
            LIMIT ?
        """, (scene, goal, instruction, max(1, int(limit)))).fetchall()
        conn.close()

        signatures: Dict[str, int] = {}
        recent_plans = []
        for r in rows:
            sig = str(r["plan_signature"] or "")
            if not sig:
                continue
            signatures[sig] = signatures.get(sig, 0) + 1
            try:
                steps = json.loads(r["plan_steps"]) if r["plan_steps"] else []
            except Exception:
                steps = []
            recent_plans.append({
                "signature": sig,
                "reason": str(r["failure_reason"] or ""),
                "steps": steps[:8],
            })

        # Avoid every seen failed signature, prioritize repeated ones in prompt.
        avoid = sorted(signatures.keys(), key=lambda s: signatures[s], reverse=True)
        return {
            "avoid_plan_signatures": avoid,
            "failed_signature_counts": signatures,
            "recent_failed_plans": recent_plans[:3],
        }

    def record_successful_plan(self,
                               scene: str,
                               instruction: str,
                               goal: str,
                               plan: List[Dict[str, Any]],
                               duration: float = 0.0):
        """Persist successful plan steps so they can be reused as best-known sequences."""
        if not plan:
            return
        signature = self._compute_plan_signature(plan)
        conn = self.memory_store.get_connection()
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO successful_task_plans(
                timestamp, scene, instruction, goal, plan_signature, plan_steps, duration
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            time.time(),
            scene,
            instruction[:500],
            goal[:300],
            signature,
            json.dumps(plan, ensure_ascii=True),
            float(duration or 0.0)
        ))

        cur.execute("""
            DELETE FROM successful_task_plans
            WHERE id NOT IN (
                SELECT id
                FROM successful_task_plans
                WHERE scene = ? AND goal = ? AND instruction = ?
                ORDER BY duration ASC, timestamp DESC
                LIMIT 3
            )
            AND scene = ? AND goal = ? AND instruction = ?
        """, (
            scene, goal[:300], instruction[:500],
            scene, goal[:300], instruction[:500],
        ))
        conn.commit()
        conn.close()

    def get_plan_strategy_hints(self,
                                scene: str,
                                instruction: str,
                                goal: str,
                                limit: int = 12) -> Dict[str, Any]:
        """
        Combine failed-plan avoidance + best-success reuse signals.
        """
        failed = self.get_failed_plan_advice(scene=scene, instruction=instruction, goal=goal, limit=limit)
        avoid = set(failed.get("avoid_plan_signatures", []))

        conn = self.memory_store.get_connection()
        cur = conn.cursor()
        rows = cur.execute("""
            SELECT plan_signature, plan_steps, duration
            FROM successful_task_plans
            WHERE scene = ? AND goal = ? AND instruction = ?
            ORDER BY duration ASC, timestamp DESC
            LIMIT ?
        """, (scene, goal, instruction, max(1, int(limit)))).fetchall()
        conn.close()

        preferred = None
        for r in rows:
            sig = str(r["plan_signature"] or "")
            if not sig or sig in avoid:
                continue
            try:
                steps = json.loads(r["plan_steps"]) if r["plan_steps"] else []
            except Exception:
                steps = []
            if not steps:
                continue
            preferred = {
                "signature": sig,
                "steps": steps[:15],
                "duration": float(r["duration"] or 0.0),
            }
            break

        strategic_rules: List[str] = []
        for fp in failed.get("recent_failed_plans", []):
            reason = str(fp.get("reason", "")).lower()
            if "cannot reach" in reason or "navigation" in reason:
                strategic_rules.append("If holding an object and target navigation fails, temporarily place held object on nearest stable receptacle and retry.")
            if "visibility" in reason:
                strategic_rules.append("Add explicit NavigateToObject(target) before interaction and avoid distant interaction attempts.")
            if "not holding" in reason:
                strategic_rules.append("Ensure planned PutObject uses currently held object type.")

        # Deduplicate while preserving order
        seen = set()
        deduped_rules = []
        for r in strategic_rules:
            if r in seen:
                continue
            seen.add(r)
            deduped_rules.append(r)

        return {
            "avoid_plan_signatures": list(avoid),
            "failed_signature_counts": failed.get("failed_signature_counts", {}),
            "recent_failed_plans": failed.get("recent_failed_plans", []),
            "preferred_success_plan": preferred,
            "strategic_rules": deduped_rules[:4],
        }

    def _upsert_preference_rule(self, rule_key: str, rule_text: str, delta: float):
        conn = self.memory_store.get_connection()
        cur = conn.cursor()
        now = time.time()
        cur.execute("""
            INSERT INTO preference_rules(rule_key, rule_text, strength, updates, last_updated)
            VALUES (?, ?, ?, 1, ?)
            ON CONFLICT(rule_key) DO UPDATE SET
                rule_text = excluded.rule_text,
                strength = preference_rules.strength + excluded.strength,
                updates = preference_rules.updates + 1,
                last_updated = excluded.last_updated
        """, (rule_key, rule_text, float(delta), now))
        conn.commit()
        conn.close()

    def record_interaction_feedback(self,
                                    scene: str,
                                    user_message: str,
                                    chosen_mode: str,
                                    plan_summary: str,
                                    outcome_success: Optional[bool],
                                    feedback_value: int,
                                    feedback_reason: str = ""):
        """
        Store user feedback and distill lightweight preference rules.
        feedback_value: -1 (negative), 0 (neutral), 1 (positive)
        """
        val = -1 if feedback_value < 0 else (1 if feedback_value > 0 else 0)
        conn = self.memory_store.get_connection()
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO interaction_feedback(
                timestamp, scene, user_message, chosen_mode, plan_summary,
                outcome_success, feedback_value, feedback_reason
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            time.time(),
            scene,
            user_message,
            chosen_mode,
            plan_summary,
            None if outcome_success is None else int(bool(outcome_success)),
            val,
            feedback_reason[:300]
        ))
        conn.commit()
        conn.close()

        msg_l = (user_message or "").lower()
        reason_l = (feedback_reason or "").lower()
        combined = f"{msg_l} {reason_l}"

        if val < 0:
            if chosen_mode == "TASK":
                self._upsert_preference_rule(
                    rule_key="prefer_info_over_task",
                    rule_text="For informational prompts, user prefers INFO mode instead of TASK execution.",
                    delta=0.4
                )
            if "too long" in combined or "short" in combined:
                self._upsert_preference_rule(
                    rule_key="concise_task_feedback",
                    rule_text="User prefers concise explanations during/after TASK mode.",
                    delta=0.5
                )
            if "many step" in combined or "too many step" in combined:
                self._upsert_preference_rule(
                    rule_key="fewer_steps_pick_place",
                    rule_text="For manipulation tasks, user prefers shorter plans with fewer steps.",
                    delta=0.5
                )
        elif val > 0 and chosen_mode:
            self._upsert_preference_rule(
                rule_key=f"positive_mode_{chosen_mode.lower()}",
                rule_text=f"User often accepts {chosen_mode} routing in similar contexts.",
                delta=0.2
            )

    def get_preference_rules(self, limit: int = 8) -> List[str]:
        conn = self.memory_store.get_connection()
        cur = conn.cursor()
        rows = cur.execute("""
            SELECT rule_text, strength
            FROM preference_rules
            ORDER BY strength DESC, last_updated DESC
            LIMIT ?
        """, (max(1, int(limit)),)).fetchall()
        conn.close()

        out: List[str] = []
        for r in rows:
            out.append(f"{str(r['rule_text'])} (strength={float(r['strength'] or 0):.2f})")
        return out

    def get_recent_feedback(self, limit: int = 10) -> List[Dict[str, Any]]:
        conn = self.memory_store.get_connection()
        cur = conn.cursor()
        rows = cur.execute("""
            SELECT timestamp, scene, user_message, chosen_mode, feedback_value, feedback_reason
            FROM interaction_feedback
            ORDER BY id DESC
            LIMIT ?
        """, (max(1, int(limit)),)).fetchall()
        conn.close()

        out: List[Dict[str, Any]] = []
        for row in rows:
            out.append({
                "timestamp": float(row["timestamp"] or 0),
                "scene": str(row["scene"] or ""),
                "user_message": str(row["user_message"] or ""),
                "chosen_mode": str(row["chosen_mode"] or ""),
                "feedback_value": row["feedback_value"],
                "feedback_reason": str(row["feedback_reason"] or ""),
            })
        return out

    def get_recent_episodic_memories(self, limit: int = 10) -> List[Dict[str, Any]]:
        rows = self.memory_search(
            query="",
            memory_types=["episodic"],
            limit=max(1, int(limit)),
            max_tokens=5000,
        )
        out: List[Dict[str, Any]] = []
        for row in rows:
            out.append({
                "timestamp": float(row.get("updated_at") or 0),
                "scene": str(row.get("scene") or ""),
                "goal": str(row.get("goal_state") or row.get("title") or ""),
                "success": bool(float(row.get("success_rate", 0.0)) >= 1.0),
                "steps": len(row.get("plan_skeleton") or []),
            })
        return out


    def _action_to_subtask(self, step: Dict[str, Any]) -> Optional[str]:
        """Convert an action dict into a concise intermediate subtask string."""
        if not isinstance(step, dict):
            return None

        action = str(step.get("action", "")).strip()
        obj = str(step.get("objectType", "")).strip()
        target = str(step.get("target", "")).strip()

        if not action:
            return None

        if action == "NavigateToObject":
            return f"go near {obj}".strip()
        if action == "NavigateToLocation":
            x = step.get("x")
            z = step.get("z")
            if x is not None and z is not None:
                return f"move to location ({x}, {z})"
            return "move to target location"
        if action == "PickupObject":
            return f"pick up {obj}".strip()
        if action == "PutObject":
            if obj and target:
                return f"place {obj} on {target}"
            if target:
                return f"place held object on {target}"
            return "place held object"
        if action == "OpenObject":
            return f"open {obj}".strip()
        if action == "CloseObject":
            return f"close {obj}".strip()
        if action == "ToggleObjectOn":
            return f"turn on {obj}".strip()
        if action == "ToggleObjectOff":
            return f"turn off {obj}".strip()

        return action.lower()

    def suggest_intermediate_tasks(self, goal: str, scene: str, limit: int = 6) -> List[str]:
        """
        Build intermediate subtasks from successful memory only.
        Uses known procedure first, then reinforces with frequent successful episodes.
        """
        ordered: List[str] = []
        freq: Dict[str, int] = defaultdict(int)
        structured = self.memory_search(
            query=goal,
            memory_types=["procedural", "reflective", "episodic"],
            scene=scene,
            limit=12,
            max_tokens=3000,
        )

        for item in structured:
            for plan_step in item.get("plan_skeleton", []):
                if isinstance(plan_step, str):
                    parts = plan_step.split(":", 1)
                    normalized_step = {"action": parts[0], "objectType": parts[1] if len(parts) > 1 else ""}
                else:
                    normalized_step = plan_step
                subtask = self._action_to_subtask(normalized_step)
                if not subtask:
                    continue
                if subtask not in ordered:
                    ordered.append(subtask)
                freq[subtask] += 2 if item.get("memory_type") == "procedural" else 1

        if not freq:
            procedure = self.procedural.retrieve_procedure(goal)
            if procedure:
                for step in procedure.get("steps", []):
                    subtask = self._action_to_subtask(step)
                    if not subtask:
                        continue
                    if subtask not in ordered:
                        ordered.append(subtask)
                    freq[subtask] += 2

            episodes = self.episodic.retrieve_similar_episodes(goal, scene, limit=8)
            for ep in episodes:
                if not ep.get("success", False):
                    continue
                for step in ep.get("actions", []):
                    subtask = self._action_to_subtask(step)
                    if not subtask:
                        continue
                    if subtask not in ordered:
                        ordered.append(subtask)
                    freq[subtask] += 1

        if not freq:
            return []

        ranked = sorted(ordered, key=lambda s: (-freq.get(s, 0), ordered.index(s)))
        return ranked[:max(1, int(limit))]

    def get_task_insights(self, goal: str, scene: str) -> Dict:
        """Get robust insights for solving a task, including cross-scenario fallback."""
        exact_episodes = self.episodic.retrieve_similar_episodes(goal, scene)
        structured_hits = self.memory_search(
            query=goal,
            memory_types=["procedural", "episodic", "reflective", "constraint", "semantic"],
            scene=scene,
            limit=10,
            max_tokens=2500,
        )
        exact_procedure = None
        for hit in structured_hits:
            if hit.get("memory_type") != "procedural":
                continue
            exact_procedure = {
                "procedure_id": hit.get("memory_id"),
                "goal": hit.get("goal_state") or hit.get("title"),
                "steps": [
                    self._plan_string_to_step(step)
                    for step in hit.get("plan_skeleton", [])
                    if self._plan_string_to_step(step)
                ],
                "success_rate": float(hit.get("success_rate") or 0.0),
                "avg_duration": float((hit.get("metadata") or {}).get("avg_duration", 0.0)),
                "memory_id": hit.get("memory_id"),
            }
            break
        if exact_procedure is None:
            exact_procedure = self.procedural.retrieve_procedure(goal)

        exact_successes = [
            hit for hit in structured_hits
            if hit.get("memory_type") == "episodic" and float(hit.get("success_rate", 0.0)) >= 1.0
        ]
        if exact_successes:
            success_rate = (
                sum(float(hit.get("success_rate") or 0.0) for hit in exact_successes) / len(exact_successes),
                len(exact_successes),
            )
        else:
            success_rate = self.episodic.get_success_rate(goal, scene)
        scene_memory = self.scene_memory.get_scene_memory(scene)

        generalized_episodes: List[Dict[str, Any]] = []
        generalized_procedure: Optional[Dict[str, Any]] = None
        reflective_hints = [hit for hit in structured_hits if hit.get("memory_type") == "reflective"]
        constraints = [hit for hit in structured_hits if hit.get("memory_type") == "constraint"]
        facts = [hit for hit in structured_hits if hit.get("memory_type") == "semantic"]

        # If local memory is sparse, borrow successful patterns from similar goals/scenes.
        if len(exact_episodes) < 2:
            generalized_episodes = self._retrieve_generalized_episodes(goal, scene, limit=5)

        if exact_procedure is None:
            generalized_procedure = self._retrieve_generalized_procedure(goal)

        insights = {
            'similar_episodes': exact_episodes,
            'known_procedure': exact_procedure,
            'success_rate': success_rate,
            'scene_memory': scene_memory,
            'generalized_episodes': generalized_episodes,
            'generalized_procedure': generalized_procedure,
            'reflective_memories': reflective_hints,
            'constraint_memories': constraints,
            'semantic_memories': facts,
            'structured_results': structured_hits,
        }
        return insights

    def _plan_string_to_step(self, value: Any) -> Optional[Dict[str, str]]:
        if isinstance(value, dict):
            return value
        text = str(value or "").strip()
        if not text:
            return None
        parts = text.split(":", 1)
        return {
            "action": parts[0],
            "objectType": parts[1] if len(parts) > 1 else "",
            "target": "",
        }

    def _goal_signature(self, goal: str) -> set:
        """Create normalized token signature for fuzzy goal matching."""
        text = (goal or "").lower()
        tokens = re.findall(r"[a-z0-9]+", text)
        stop = {
            "the", "a", "an", "to", "in", "on", "at", "from", "and", "with", "for",
            "of", "using", "use", "get", "put", "go", "find", "arrange", "setup"
        }
        return {t for t in tokens if t not in stop and len(t) >= 3}

    def _goal_similarity(self, goal_a: str, goal_b: str) -> float:
        """Jaccard similarity over goal token signatures."""
        sa = self._goal_signature(goal_a)
        sb = self._goal_signature(goal_b)
        if not sa and not sb:
            return 0.0
        inter = len(sa.intersection(sb))
        union = max(1, len(sa.union(sb)))
        return inter / union

    def _retrieve_generalized_episodes(self, goal: str, scene: str, limit: int = 5) -> List[Dict[str, Any]]:
        """Fetch successful episodes from related goals/scenes when exact history is sparse."""
        conn = self.memory_store.get_connection()
        cur = conn.cursor()
        rows = cur.execute("""
            SELECT task_id, scene, goal, actions, success, duration, objects_involved, timestamp
            FROM episodic_memories
            WHERE success = 1
            ORDER BY importance_score DESC, timestamp DESC
            LIMIT 150
        """).fetchall()
        conn.close()

        ranked: List[Tuple[float, Dict[str, Any]]] = []
        now = time.time()
        for r in rows:
            ep_goal = str(r["goal"] or "")
            sim = self._goal_similarity(goal, ep_goal)
            if sim < 0.15:
                continue

            scene_bonus = 0.15 if str(r["scene"] or "") == scene else 0.0
            score = sim + scene_bonus
            ranked.append((score, {
                "task_id": r["task_id"],
                "scene": r["scene"],
                "goal": ep_goal,
                "actions": json.loads(r["actions"]) if r["actions"] else [],
                "success": bool(r["success"]),
                "duration": float(r["duration"] or 0),
                "objects": json.loads(r["objects_involved"]) if r["objects_involved"] else [],
                "steps": len(json.loads(r["actions"]) if r["actions"] else []),
                "age_seconds": now - float(r["timestamp"] or now),
                "similarity": round(sim, 3),
            }))

        ranked.sort(key=lambda x: x[0], reverse=True)
        return [ep for _, ep in ranked[:limit]]

    def _retrieve_generalized_procedure(self, goal: str) -> Optional[Dict[str, Any]]:
        """Find a successful procedure from similar goals when no exact procedure exists."""
        conn = self.memory_store.get_connection()
        cur = conn.cursor()
        rows = cur.execute("""
            SELECT procedure_id, goal, steps, success_rate, avg_duration
            FROM procedural_memories
            ORDER BY success_rate DESC, last_used DESC
            LIMIT 100
        """).fetchall()
        conn.close()

        best = None
        best_score = 0.0
        for r in rows:
            g = str(r["goal"] or "")
            sim = self._goal_similarity(goal, g)
            if sim <= 0.2:
                continue
            score = sim * float(r["success_rate"] or 0.0)
            if score > best_score:
                best_score = score
                best = {
                    "procedure_id": r["procedure_id"],
                    "goal": g,
                    "steps": json.loads(r["steps"]) if r["steps"] else [],
                    "success_rate": float(r["success_rate"] or 0),
                    "avg_duration": float(r["avg_duration"] or 0),
                    "similarity": round(sim, 3),
                    "generalized": True,
                }

        return best

    def cleanup_memories(self):
        """Perform memory maintenance"""
        self.episodic.cleanup_old_memories()
        self.structured.decay_memories()
        self.structured.consolidate()
        print("✅ Memory cleanup completed")

    def clear_all_memories(self):
        """Delete all persisted memory contents while keeping the schema intact."""
        conn = self.memory_store.get_connection()
        cur = conn.cursor()
        tables = [
            "episodic_memories",
            "semantic_memories",
            "procedural_memories",
            "object_knowledge",
            "scene_knowledge",
            "tasks",
            "planner_method_stats",
            "interaction_feedback",
            "preference_rules",
            "failed_task_plans",
            "successful_task_plans",
            "memory_entries",
            "memory_links",
            "memory_audit_log",
        ]
        for table in tables:
            cur.execute(f"DELETE FROM {table}")
        conn.commit()
        conn.close()
        print("✅ All memory cleared")

    def get_memory_stats(self) -> Dict:
        """Get statistics about agent memory"""
        conn = self.memory_store.get_connection()
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(*) FROM episodic_memories")
        episodic_count = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM semantic_memories")
        semantic_count = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM procedural_memories")
        procedural_count = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM object_knowledge")
        object_count = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM scene_knowledge")
        scene_count = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM interaction_feedback")
        feedback_count = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM preference_rules")
        preference_count = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM failed_task_plans")
        failed_plan_count = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM successful_task_plans")
        success_plan_count = cursor.fetchone()[0]

        structured = self.structured.stats()

        conn.close()

        return {
            'episodic_memories': episodic_count,
            'semantic_facts': semantic_count,
            'procedures_learned': procedural_count,
            'object_knowledge_entries': object_count,
            'scenes_learned': scene_count,
            'feedback_records': feedback_count,
            'preference_rules': preference_count,
            'failed_plan_records': failed_plan_count,
            'successful_plan_records': success_plan_count,
            'canonical_memories': sum(v for k, v in structured.items() if k != "audit_logs"),
            'memory_audit_logs': structured.get("audit_logs", 0),
            'procedural_elite_memories': structured.get("procedural", 0),
        }

    def print_memory_summary(self):
        stats = self.get_memory_stats()
        print("\n🧠 Memory System Summary")
        print("-" * 30)
        for k, v in stats.items():
            print(f"{k}: {v}")

    def generate_memory_report(self) -> Dict:
        stats = self.get_memory_stats()
        return {
            "timestamp": datetime.now().isoformat(),
            "stats": stats
        }
