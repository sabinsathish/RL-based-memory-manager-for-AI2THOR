import hashlib
import json
import math
import re
import time
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


MEMORY_TYPES = {"episodic", "procedural", "semantic", "reflective", "constraint"}
DEFAULT_PROCEDURAL_LIMIT = 50


def _now() -> float:
    return time.time()


def _json_loads(value: Any, default: Any) -> Any:
    if not value:
        return default
    try:
        return json.loads(value)
    except Exception:
        return default


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True)


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _token_weights(text: str) -> Dict[str, float]:
    stop = {
        "the", "a", "an", "to", "in", "on", "at", "for", "of", "and", "or", "is", "are",
        "with", "from", "that", "this", "then", "into", "user", "agent", "task", "memory",
    }
    weights: Dict[str, float] = {}
    for token in _tokenize(text):
        if len(token) < 2 or token in stop:
            continue
        weights[token] = weights.get(token, 0.0) + 1.0
    return weights


def _cosine_similarity(left: str, right: str) -> float:
    a = _token_weights(left)
    b = _token_weights(right)
    if not a or not b:
        return 0.0
    dot = sum(a[token] * b.get(token, 0.0) for token in a)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a <= 0 or norm_b <= 0:
        return 0.0
    return dot / (norm_a * norm_b)


class CanonicalMemoryEngine:
    """Structured memory engine with typed memories, dedup, retrieval, and consolidation."""

    def __init__(self, store: Any, procedural_limit: int = DEFAULT_PROCEDURAL_LIMIT):
        self.store = store
        self.procedural_limit = procedural_limit
        self._init_schema()

    def _init_schema(self) -> None:
        conn = self.store.get_connection()
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id TEXT UNIQUE,
                memory_type TEXT,
                title TEXT,
                content TEXT,
                canonical_text TEXT,
                signature TEXT,
                status TEXT DEFAULT 'active',
                confidence REAL DEFAULT 0.5,
                salience REAL DEFAULT 0.5,
                success_rate REAL DEFAULT 0.0,
                usage_count INTEGER DEFAULT 0,
                reinforcement_count INTEGER DEFAULT 0,
                decay_score REAL DEFAULT 1.0,
                novelty_penalty REAL DEFAULT 0.0,
                created_at REAL,
                updated_at REAL,
                last_used_at REAL,
                valid_from REAL,
                valid_to REAL,
                source_task_id TEXT,
                environment TEXT,
                scene TEXT,
                tags TEXT,
                entities TEXT,
                constraints TEXT,
                goal_state TEXT,
                plan_skeleton TEXT,
                failure_fixes TEXT,
                metadata TEXT,
                pii_redacted INTEGER DEFAULT 0
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_links (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                src_memory_id TEXT,
                dst_memory_id TEXT,
                link_type TEXT,
                weight REAL DEFAULT 1.0,
                created_at REAL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL,
                action TEXT,
                reason TEXT,
                memory_id TEXT,
                memory_type TEXT,
                summary TEXT
            )
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_memory_type_status ON memory_entries(memory_type, status)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_memory_signature ON memory_entries(signature)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_memory_scene ON memory_entries(scene, memory_type)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_memory_validity ON memory_entries(valid_from, valid_to)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_memory_links_src ON memory_links(src_memory_id)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_memory_links_dst ON memory_links(dst_memory_id)")
        conn.commit()
        conn.close()

    def _audit(self, action: str, reason: str, memory: Optional[Dict[str, Any]] = None) -> None:
        conn = self.store.get_connection()
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO memory_audit_log(timestamp, action, reason, memory_id, memory_type, summary)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                _now(),
                action,
                (reason or "")[:300],
                None if not memory else memory.get("memory_id"),
                None if not memory else memory.get("memory_type"),
                None if not memory else str(memory.get("title") or memory.get("content") or "")[:300],
            ),
        )
        conn.commit()
        conn.close()

    def _redact_text(self, text: str) -> Tuple[str, bool]:
        value = str(text or "")
        redacted = value
        patterns = [
            (r"Bearer\s+[A-Za-z0-9_\-./=:+]+", "Bearer [REDACTED]"),
            (r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "[REDACTED_EMAIL]"),
            (r"\b\d{3}[-.\s]?\d{2}[-.\s]?\d{4}\b", "[REDACTED_ID]"),
            (r"\b(?:\d[ -]*?){13,16}\b", "[REDACTED_NUMBER]"),
        ]
        changed = False
        for pattern, repl in patterns:
            new_value = re.sub(pattern, repl, redacted)
            if new_value != redacted:
                redacted = new_value
                changed = True
        return redacted, changed

    def _normalize_memory(self, memory: Dict[str, Any]) -> Dict[str, Any]:
        now = _now()
        mem = dict(memory or {})
        mem_type = str(mem.get("memory_type") or mem.get("type") or "semantic").lower().strip()
        if mem_type not in MEMORY_TYPES:
            mem_type = "semantic"

        title, title_redacted = self._redact_text(str(mem.get("title") or ""))
        content, content_redacted = self._redact_text(str(mem.get("content") or ""))
        canonical_text, canonical_redacted = self._redact_text(str(mem.get("canonical_text") or ""))
        if not canonical_text:
            canonical_text = self._build_canonical_text(mem)

        entities = sorted({str(v) for v in (mem.get("entities") or []) if str(v).strip()})
        tags = sorted({str(v) for v in (mem.get("tags") or []) if str(v).strip()})
        constraints = sorted({str(v) for v in (mem.get("constraints") or []) if str(v).strip()})
        failure_fixes = list(mem.get("failure_fixes") or [])
        plan_skeleton = list(mem.get("plan_skeleton") or [])
        metadata = dict(mem.get("metadata") or {})

        valid_from = float(mem.get("valid_from") or now)
        valid_to = mem.get("valid_to")
        if valid_to is not None:
            try:
                valid_to = float(valid_to)
            except Exception:
                valid_to = None

        normalized = {
            "memory_id": str(mem.get("memory_id") or hashlib.sha1(f"{mem_type}:{title}:{canonical_text}:{now}".encode("utf-8")).hexdigest()),
            "memory_type": mem_type,
            "title": title[:300],
            "content": content[:2000],
            "canonical_text": canonical_text[:4000],
            "signature": str(mem.get("signature") or self._build_signature(mem_type, title, content, canonical_text, entities, constraints)),
            "status": str(mem.get("status") or "active"),
            "confidence": max(0.0, min(1.0, float(mem.get("confidence", 0.6)))),
            "salience": max(0.0, min(1.0, float(mem.get("salience", 0.5)))),
            "success_rate": max(0.0, min(1.0, float(mem.get("success_rate", 0.0)))),
            "usage_count": max(0, int(mem.get("usage_count", 0))),
            "reinforcement_count": max(0, int(mem.get("reinforcement_count", 0))),
            "decay_score": max(0.0, float(mem.get("decay_score", 1.0))),
            "novelty_penalty": max(0.0, float(mem.get("novelty_penalty", 0.0))),
            "created_at": float(mem.get("created_at") or now),
            "updated_at": float(mem.get("updated_at") or now),
            "last_used_at": float(mem.get("last_used_at") or now),
            "valid_from": valid_from,
            "valid_to": valid_to,
            "source_task_id": str(mem.get("source_task_id") or ""),
            "environment": str(mem.get("environment") or ""),
            "scene": str(mem.get("scene") or ""),
            "tags": tags,
            "entities": entities,
            "constraints": constraints,
            "goal_state": str(mem.get("goal_state") or ""),
            "plan_skeleton": plan_skeleton,
            "failure_fixes": failure_fixes,
            "metadata": metadata,
            "pii_redacted": int(title_redacted or content_redacted or canonical_redacted),
        }
        return normalized

    def _build_signature(
        self,
        mem_type: str,
        title: str,
        content: str,
        canonical_text: str,
        entities: Sequence[str],
        constraints: Sequence[str],
    ) -> str:
        normalized = {
            "memory_type": mem_type,
            "title": title.lower().strip(),
            "content": content.lower().strip(),
            "canonical_text": canonical_text.lower().strip(),
            "entities": list(entities),
            "constraints": list(constraints),
        }
        raw = _json_dumps(normalized)
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def _build_canonical_text(self, memory: Dict[str, Any]) -> str:
        parts = [
            str(memory.get("memory_type") or memory.get("type") or ""),
            str(memory.get("title") or ""),
            str(memory.get("goal_state") or ""),
            str(memory.get("content") or ""),
            "entities=" + ", ".join(str(v) for v in (memory.get("entities") or [])),
            "constraints=" + ", ".join(str(v) for v in (memory.get("constraints") or [])),
        ]
        steps = memory.get("plan_skeleton") or []
        if steps:
            parts.append("plan=" + " | ".join(str(step) for step in steps[:12]))
        fixes = memory.get("failure_fixes") or []
        if fixes:
            parts.append("fixes=" + " | ".join(str(item) for item in fixes[:12]))
        return "\n".join(part for part in parts if part.strip())

    def _row_to_memory(self, row: Any) -> Dict[str, Any]:
        return {
            "memory_id": row["memory_id"],
            "memory_type": row["memory_type"],
            "title": row["title"],
            "content": row["content"],
            "canonical_text": row["canonical_text"],
            "signature": row["signature"],
            "status": row["status"],
            "confidence": float(row["confidence"] or 0.0),
            "salience": float(row["salience"] or 0.0),
            "success_rate": float(row["success_rate"] or 0.0),
            "usage_count": int(row["usage_count"] or 0),
            "reinforcement_count": int(row["reinforcement_count"] or 0),
            "decay_score": float(row["decay_score"] or 1.0),
            "novelty_penalty": float(row["novelty_penalty"] or 0.0),
            "created_at": float(row["created_at"] or 0.0),
            "updated_at": float(row["updated_at"] or 0.0),
            "last_used_at": float(row["last_used_at"] or 0.0),
            "valid_from": float(row["valid_from"] or 0.0),
            "valid_to": None if row["valid_to"] is None else float(row["valid_to"]),
            "source_task_id": row["source_task_id"] or "",
            "environment": row["environment"] or "",
            "scene": row["scene"] or "",
            "tags": _json_loads(row["tags"], []),
            "entities": _json_loads(row["entities"], []),
            "constraints": _json_loads(row["constraints"], []),
            "goal_state": row["goal_state"] or "",
            "plan_skeleton": _json_loads(row["plan_skeleton"], []),
            "failure_fixes": _json_loads(row["failure_fixes"], []),
            "metadata": _json_loads(row["metadata"], {}),
            "pii_redacted": bool(row["pii_redacted"]),
        }

    def _load_active_memories(self, memory_types: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
        conn = self.store.get_connection()
        cur = conn.cursor()
        params: List[Any] = []
        query = "SELECT * FROM memory_entries WHERE status = 'active' AND (valid_to IS NULL OR valid_to > ?)"
        params.append(_now())
        if memory_types:
            normalized = [str(m).lower() for m in memory_types if str(m).lower() in MEMORY_TYPES]
            if normalized:
                query += f" AND memory_type IN ({','.join(['?'] * len(normalized))})"
                params.extend(normalized)
        rows = cur.execute(query, params).fetchall()
        conn.close()
        return [self._row_to_memory(row) for row in rows]

    def _merge_memory(self, existing: Dict[str, Any], incoming: Dict[str, Any]) -> Dict[str, Any]:
        merged = dict(existing)
        merged["title"] = incoming["title"] or existing["title"]
        merged["content"] = incoming["content"] or existing["content"]
        merged["canonical_text"] = incoming["canonical_text"] or existing["canonical_text"]
        merged["confidence"] = max(existing["confidence"], incoming["confidence"])
        merged["salience"] = max(existing["salience"], incoming["salience"])
        merged["success_rate"] = (
            (existing["success_rate"] * max(existing["usage_count"], 1)) +
            (incoming["success_rate"] * max(incoming["usage_count"], 1))
        ) / max(existing["usage_count"] + incoming["usage_count"], 1)
        merged["usage_count"] = existing["usage_count"] + max(1, incoming["usage_count"])
        merged["reinforcement_count"] = existing["reinforcement_count"] + incoming["reinforcement_count"]
        merged["last_used_at"] = max(existing["last_used_at"], incoming["last_used_at"])
        merged["updated_at"] = _now()
        merged["entities"] = sorted(set(existing["entities"]) | set(incoming["entities"]))
        merged["tags"] = sorted(set(existing["tags"]) | set(incoming["tags"]))
        merged["constraints"] = sorted(set(existing["constraints"]) | set(incoming["constraints"]))
        merged["failure_fixes"] = self._merge_unique_list(existing["failure_fixes"], incoming["failure_fixes"])
        merged["plan_skeleton"] = incoming["plan_skeleton"] or existing["plan_skeleton"]
        merged["metadata"] = self._merge_metadata(existing["metadata"], incoming["metadata"])
        merged["novelty_penalty"] = min(1.0, max(existing["novelty_penalty"], incoming["novelty_penalty"]) + 0.05)
        return merged

    def _merge_metadata(self, left: Dict[str, Any], right: Dict[str, Any]) -> Dict[str, Any]:
        merged = dict(left or {})
        for key, value in (right or {}).items():
            if isinstance(value, list) and isinstance(merged.get(key), list):
                merged[key] = self._merge_unique_list(merged[key], value)
            elif isinstance(value, dict) and isinstance(merged.get(key), dict):
                nested = dict(merged[key])
                nested.update(value)
                merged[key] = nested
            else:
                merged[key] = value
        return merged

    def _merge_unique_list(self, left: Sequence[Any], right: Sequence[Any]) -> List[Any]:
        out: List[Any] = []
        seen = set()
        for item in list(left or []) + list(right or []):
            marker = _json_dumps(item) if isinstance(item, (dict, list)) else str(item)
            if marker in seen:
                continue
            seen.add(marker)
            out.append(item)
        return out

    def _expire_conflicting_facts(self, memory: Dict[str, Any], reason: str) -> None:
        if memory["memory_type"] not in {"semantic", "constraint"}:
            return
        conn = self.store.get_connection()
        cur = conn.cursor()
        rows = cur.execute(
            """
            SELECT * FROM memory_entries
            WHERE status = 'active'
              AND memory_type = ?
              AND title = ?
              AND signature != ?
              AND (valid_to IS NULL OR valid_to > ?)
            """,
            (memory["memory_type"], memory["title"], memory["signature"], _now()),
        ).fetchall()
        for row in rows:
            prior = self._row_to_memory(row)
            cur.execute(
                "UPDATE memory_entries SET valid_to = ?, updated_at = ? WHERE memory_id = ?",
                (_now(), _now(), prior["memory_id"]),
            )
            cur.execute(
                """
                INSERT INTO memory_links(src_memory_id, dst_memory_id, link_type, weight, created_at)
                VALUES (?, ?, 'supersedes', 1.0, ?)
                """,
                (memory["memory_id"], prior["memory_id"], _now()),
            )
            self._audit("expire", reason, prior)
        conn.commit()
        conn.close()

    def _fetch_by_signature(self, signature: str) -> Optional[Dict[str, Any]]:
        conn = self.store.get_connection()
        cur = conn.cursor()
        row = cur.execute(
            "SELECT * FROM memory_entries WHERE signature = ? AND status = 'active' ORDER BY updated_at DESC LIMIT 1",
            (signature,),
        ).fetchone()
        conn.close()
        return None if row is None else self._row_to_memory(row)

    def _fetch_similar(self, memory: Dict[str, Any], threshold: float = 0.86) -> Optional[Dict[str, Any]]:
        candidates = self._load_active_memories(memory_types=[memory["memory_type"]])
        best = None
        best_score = threshold
        for candidate in candidates:
            if candidate["signature"] == memory["signature"]:
                continue
            score = _cosine_similarity(memory["canonical_text"], candidate["canonical_text"])
            if memory["scene"] and candidate["scene"] and memory["scene"] == candidate["scene"]:
                score += 0.05
            if set(memory["entities"]) and set(memory["entities"]).intersection(candidate["entities"]):
                score += 0.05
            if score > best_score:
                best_score = score
                best = candidate
        return best

    def upsert_memory(self, memory: Dict[str, Any], reason: str = "") -> Dict[str, Any]:
        normalized = self._normalize_memory(memory)
        existing = self._fetch_by_signature(normalized["signature"])
        if existing is None:
            existing = self._fetch_similar(normalized)

        if existing is not None:
            merged = self._merge_memory(existing, normalized)
            self._write_memory(merged, replace=True)
            self._audit("merge", reason or "dedup", merged)
            return merged

        self._expire_conflicting_facts(normalized, reason or "truth_evolution")
        self._write_memory(normalized, replace=False)
        self._audit("store", reason or "upsert", normalized)
        if normalized["memory_type"] == "procedural":
            self._enforce_procedural_limit()
        return normalized

    def _write_memory(self, memory: Dict[str, Any], replace: bool) -> None:
        conn = self.store.get_connection()
        cur = conn.cursor()
        verb = "INSERT OR REPLACE" if replace else "INSERT"
        cur.execute(
            f"""
            {verb} INTO memory_entries(
                memory_id, memory_type, title, content, canonical_text, signature, status,
                confidence, salience, success_rate, usage_count, reinforcement_count,
                decay_score, novelty_penalty, created_at, updated_at, last_used_at, valid_from, valid_to,
                source_task_id, environment, scene, tags, entities, constraints, goal_state,
                plan_skeleton, failure_fixes, metadata, pii_redacted
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                memory["memory_id"],
                memory["memory_type"],
                memory["title"],
                memory["content"],
                memory["canonical_text"],
                memory["signature"],
                memory["status"],
                memory["confidence"],
                memory["salience"],
                memory["success_rate"],
                memory["usage_count"],
                memory["reinforcement_count"],
                memory["decay_score"],
                memory["novelty_penalty"],
                memory["created_at"],
                memory["updated_at"],
                memory["last_used_at"],
                memory["valid_from"],
                memory["valid_to"],
                memory["source_task_id"],
                memory["environment"],
                memory["scene"],
                _json_dumps(memory["tags"]),
                _json_dumps(memory["entities"]),
                _json_dumps(memory["constraints"]),
                memory["goal_state"],
                _json_dumps(memory["plan_skeleton"]),
                _json_dumps(memory["failure_fixes"]),
                _json_dumps(memory["metadata"]),
                memory["pii_redacted"],
            ),
        )
        conn.commit()
        conn.close()

    def forget(self, query: str = "", memory_id: str = "") -> int:
        conn = self.store.get_connection()
        cur = conn.cursor()
        if memory_id:
            cur.execute("UPDATE memory_entries SET status = 'forgotten', updated_at = ? WHERE memory_id = ?", (_now(), memory_id))
            count = cur.rowcount
        else:
            pattern = f"%{query.strip()}%"
            cur.execute(
                """
                UPDATE memory_entries
                SET status = 'forgotten', updated_at = ?
                WHERE title LIKE ? OR content LIKE ? OR canonical_text LIKE ?
                """,
                (_now(), pattern, pattern, pattern),
            )
            count = cur.rowcount
        conn.commit()
        conn.close()
        self._audit("forget", f"query={query or memory_id}", None)
        return count

    def add_memory_link(self, src_memory_id: str, dst_memory_id: str, link_type: str, weight: float = 1.0) -> None:
        conn = self.store.get_connection()
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO memory_links(src_memory_id, dst_memory_id, link_type, weight, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (src_memory_id, dst_memory_id, link_type[:80], float(weight), _now()),
        )
        conn.commit()
        conn.close()

    def reinforce(self, memory_ids: Sequence[str], helped: bool = True) -> None:
        if not memory_ids:
            return
        conn = self.store.get_connection()
        cur = conn.cursor()
        for memory_id in memory_ids:
            cur.execute(
                """
                UPDATE memory_entries
                SET reinforcement_count = reinforcement_count + 1,
                    usage_count = usage_count + 1,
                    last_used_at = ?,
                    decay_score = CASE
                        WHEN ? THEN MIN(2.0, decay_score + 0.15)
                        ELSE MAX(0.2, decay_score - 0.1)
                    END,
                    salience = CASE
                        WHEN ? THEN MIN(1.0, salience + 0.05)
                        ELSE MAX(0.05, salience - 0.05)
                    END,
                    updated_at = ?
                WHERE memory_id = ?
                """,
                (_now(), 1 if helped else 0, 1 if helped else 0, _now(), memory_id),
            )
        conn.commit()
        conn.close()

    def decay_memories(self) -> None:
        conn = self.store.get_connection()
        cur = conn.cursor()
        rows = cur.execute(
            """
            SELECT memory_id, last_used_at, salience, decay_score
            FROM memory_entries
            WHERE status = 'active'
            """
        ).fetchall()
        now = _now()
        for row in rows:
            age_days = max(0.0, (now - float(row["last_used_at"] or now)) / 86400.0)
            decay_multiplier = math.exp(-0.08 * age_days)
            salience = max(0.02, min(1.0, float(row["salience"] or 0.5) * decay_multiplier))
            decay_score = max(0.1, min(2.0, float(row["decay_score"] or 1.0) * decay_multiplier))
            cur.execute(
                "UPDATE memory_entries SET salience = ?, decay_score = ?, updated_at = ? WHERE memory_id = ?",
                (salience, decay_score, now, row["memory_id"]),
            )
        conn.commit()
        conn.close()

    def _linked_neighbors(self, memory_ids: Sequence[str]) -> Dict[str, List[str]]:
        if not memory_ids:
            return {}
        conn = self.store.get_connection()
        cur = conn.cursor()
        rows = cur.execute(
            f"""
            SELECT src_memory_id, dst_memory_id
            FROM memory_links
            WHERE src_memory_id IN ({','.join(['?'] * len(memory_ids))})
            """,
            list(memory_ids),
        ).fetchall()
        conn.close()
        out: Dict[str, List[str]] = defaultdict(list)
        for row in rows:
            out[str(row["src_memory_id"])].append(str(row["dst_memory_id"]))
        return out

    def search(
        self,
        query: str,
        memory_types: Optional[Sequence[str]] = None,
        scene: str = "",
        environment: str = "",
        tags: Optional[Sequence[str]] = None,
        limit: int = 8,
        max_tokens: int = 900,
    ) -> List[Dict[str, Any]]:
        candidates = self._load_active_memories(memory_types)
        requested_tags = {str(t) for t in (tags or []) if str(t).strip()}
        requested_types = {str(t).lower() for t in (memory_types or []) if str(t).strip()}
        query = query or ""
        now = _now()
        scored: List[Tuple[float, Dict[str, Any]]] = []
        for candidate in candidates:
            if scene and candidate["scene"] and candidate["scene"] != scene:
                if candidate["memory_type"] in {"episodic", "procedural"}:
                    continue
            if environment and candidate["environment"] and candidate["environment"] != environment:
                continue
            if requested_tags and not requested_tags.intersection(candidate["tags"]):
                continue

            similarity = _cosine_similarity(query, candidate["canonical_text"])
            if query.strip() and similarity < 0.08 and requested_types and candidate["memory_type"] in requested_types:
                continue

            age_days = max(0.0, (now - candidate["updated_at"]) / 86400.0)
            recency = math.exp(-0.03 * age_days)
            constraint_match = 0.0
            for constraint in candidate["constraints"]:
                if constraint.lower() in query.lower():
                    constraint_match += 0.1
            tag_match = 0.08 if requested_tags.intersection(candidate["tags"]) else 0.0
            procedural_bonus = 0.15 * candidate["success_rate"] if candidate["memory_type"] == "procedural" else 0.0
            fact_bonus = 0.12 * candidate["confidence"] if candidate["memory_type"] in {"semantic", "constraint"} else 0.0
            novelty_penalty = 0.08 * candidate["novelty_penalty"]
            score = (
                (0.45 * similarity) +
                (0.16 * recency) +
                (0.16 * candidate["salience"]) +
                (0.09 * min(1.0, candidate["decay_score"] / 1.2)) +
                procedural_bonus +
                fact_bonus +
                constraint_match +
                tag_match -
                novelty_penalty
            )
            annotated = dict(candidate)
            annotated["retrieval_score"] = round(score, 4)
            annotated["retrieval_features"] = {
                "similarity": round(similarity, 4),
                "recency": round(recency, 4),
                "constraint_match": round(constraint_match, 4),
                "success_rate": round(candidate["success_rate"], 4),
                "confidence": round(candidate["confidence"], 4),
            }
            scored.append((score, annotated))

        scored.sort(key=lambda item: item[0], reverse=True)
        selected: List[Dict[str, Any]] = []
        used_signatures = set()
        token_budget = 0
        seed_ids = [entry["memory_id"] for _, entry in scored[: max(4, limit)]]
        neighbors = self._linked_neighbors(seed_ids)
        for _, entry in scored:
            if len(selected) >= max(1, limit):
                break
            if entry["signature"] in used_signatures:
                continue
            estimated_tokens = max(20, len(entry["canonical_text"].split()))
            if token_budget + estimated_tokens > max_tokens and selected:
                break
            selected.append(entry)
            used_signatures.add(entry["signature"])
            token_budget += estimated_tokens

            for linked_id in neighbors.get(entry["memory_id"], [])[:1]:
                linked = self.get_memory(memory_id=linked_id)
                if not linked or linked["signature"] in used_signatures:
                    continue
                selected.append(linked)
                used_signatures.add(linked["signature"])
                token_budget += max(20, len(linked["canonical_text"].split()))
                if len(selected) >= max(1, limit) or token_budget > max_tokens:
                    break

        if selected:
            self.reinforce([entry["memory_id"] for entry in selected], helped=True)
        return selected[: max(1, limit)]

    def get_memory(self, memory_id: str) -> Optional[Dict[str, Any]]:
        conn = self.store.get_connection()
        cur = conn.cursor()
        row = cur.execute("SELECT * FROM memory_entries WHERE memory_id = ? LIMIT 1", (memory_id,)).fetchone()
        conn.close()
        return None if row is None else self._row_to_memory(row)

    def build_task_memories(
        self,
        task_id: str,
        scene: str,
        goal: str,
        actions: Sequence[Dict[str, Any]],
        success: bool,
        duration: float,
        objects_involved: Sequence[str],
        difficulty: float = 0.5,
        instruction: str = "",
        environment: str = "AI2-THOR",
        error: str = "",
    ) -> List[Dict[str, Any]]:
        entities = sorted({str(item) for item in objects_involved if str(item).strip()})
        plan_skeleton: List[str] = []
        for step in actions:
            if not isinstance(step, dict):
                continue
            action = str(step.get("action") or "")
            obj = str(step.get("objectType") or step.get("target") or "")
            plan_skeleton.append(f"{action}:{obj}".strip(":"))

        memories: List[Dict[str, Any]] = []
        episode = {
            "memory_type": "episodic",
            "title": f"Episode: {goal}",
            "content": f"Task {'succeeded' if success else 'failed'} in {scene} after {duration:.1f}s",
            "goal_state": goal,
            "canonical_text": (
                f"episodic event goal={goal} scene={scene} instruction={instruction} "
                f"success={success} duration={duration:.1f} objects={', '.join(entities)} "
                f"plan={' | '.join(plan_skeleton[:12])}"
            ),
            "success_rate": 1.0 if success else 0.0,
            "salience": max(0.2, min(1.0, 0.35 + (0.25 if success else 0.2) + min(0.2, difficulty * 0.2))),
            "confidence": 0.9,
            "environment": environment,
            "scene": scene,
            "entities": entities,
            "tags": [environment, scene, "task_outcome"],
            "constraints": [],
            "plan_skeleton": plan_skeleton[:12],
            "failure_fixes": ([error] if error else []),
            "source_task_id": task_id,
            "metadata": {
                "instruction": instruction,
                "duration": duration,
                "difficulty": difficulty,
                "objects_involved": list(entities),
                "success": success,
            },
        }
        memories.append(episode)

        if success and plan_skeleton:
            procedural = {
                "memory_type": "procedural",
                "title": goal,
                "content": f"Reusable procedure for {goal} in {scene}",
                "goal_state": goal,
                "canonical_text": (
                    f"procedural memory goal={goal} success procedure in {scene} "
                    f"entities={', '.join(entities)} constraints=don't move unrelated objects "
                    f"plan={' | '.join(plan_skeleton[:12])}"
                ),
                "success_rate": 1.0,
                "salience": 0.8,
                "confidence": 0.88,
                "environment": environment,
                "scene": scene,
                "entities": entities,
                "tags": [environment, scene, "elite_task"],
                "constraints": ["don't move unrelated objects"],
                "plan_skeleton": plan_skeleton[:12],
                "failure_fixes": [],
                "source_task_id": task_id,
                "metadata": {
                    "usage_count": 1,
                    "avg_duration": duration,
                    "plan_version": 1,
                },
            }
            memories.append(procedural)

        if not success and error:
            reflective = {
                "memory_type": "reflective",
                "title": f"Failure fix for {goal}",
                "content": f"When {goal} fails: {error}",
                "goal_state": goal,
                "canonical_text": f"reflective insight goal={goal} scene={scene} failure={error}",
                "success_rate": 0.0,
                "salience": 0.72,
                "confidence": 0.7,
                "environment": environment,
                "scene": scene,
                "entities": entities,
                "tags": [environment, scene, "failure_pattern"],
                "constraints": [],
                "plan_skeleton": [],
                "failure_fixes": [error],
                "source_task_id": task_id,
                "metadata": {
                    "origin": "task_failure",
                },
            }
            memories.append(reflective)

        return memories

    def consolidate(self) -> List[Dict[str, Any]]:
        episodes = self.search(query="", memory_types=["episodic"], limit=200, max_tokens=10000)
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for episode in episodes:
            goal = str(episode.get("goal_state") or episode.get("title") or "")
            grouped[goal].append(episode)

        created: List[Dict[str, Any]] = []
        for goal, group in grouped.items():
            if len(group) < 3:
                continue
            fixes: List[str] = []
            successes = 0
            for item in group:
                if item.get("success_rate", 0.0) >= 1.0:
                    successes += 1
                fixes = self._merge_unique_list(fixes, item.get("failure_fixes", []))
            summary = {
                "memory_type": "reflective",
                "title": f"Pattern: {goal}",
                "content": f"Observed {len(group)} episodes for {goal}",
                "goal_state": goal,
                "canonical_text": (
                    f"reflective pattern goal={goal} episodes={len(group)} successes={successes} "
                    f"fixes={' | '.join(str(fix) for fix in fixes[:8])}"
                ),
                "success_rate": successes / max(1, len(group)),
                "salience": min(1.0, 0.5 + (0.05 * len(group))),
                "confidence": 0.75,
                "tags": ["consolidated_pattern"],
                "entities": [],
                "constraints": [],
                "failure_fixes": fixes[:8],
                "plan_skeleton": [],
                "metadata": {
                    "episode_count": len(group),
                    "source_episode_ids": [item["memory_id"] for item in group[:12]],
                },
            }
            stored = self.upsert_memory(summary, reason="consolidation")
            created.append(stored)
            for item in group[:12]:
                self.add_memory_link(stored["memory_id"], item["memory_id"], "abstracts")
        return created

    def _enforce_procedural_limit(self) -> None:
        conn = self.store.get_connection()
        cur = conn.cursor()
        rows = cur.execute(
            """
            SELECT memory_id, success_rate, usage_count, salience, updated_at,
                   canonical_text, signature
            FROM memory_entries
            WHERE memory_type = 'procedural' AND status = 'active'
            ORDER BY success_rate DESC, usage_count DESC, salience DESC, updated_at DESC
            """
        ).fetchall()
        if len(rows) <= self.procedural_limit:
            conn.close()
            return

        keep: List[str] = []
        signatures = set()
        for row in rows:
            canonical_text = str(row["canonical_text"] or "")
            duplicate = False
            for memory_id in keep[-8:]:
                prior = self.get_memory(memory_id)
                if prior and _cosine_similarity(canonical_text, prior["canonical_text"]) > 0.92:
                    duplicate = True
                    break
            if duplicate:
                continue
            if row["signature"] in signatures:
                continue
            keep.append(str(row["memory_id"]))
            signatures.add(str(row["signature"]))
            if len(keep) >= self.procedural_limit:
                break

        keep_set = set(keep)
        for row in rows:
            memory_id = str(row["memory_id"])
            if memory_id in keep_set:
                continue
            cur.execute(
                "UPDATE memory_entries SET status = 'pruned', updated_at = ? WHERE memory_id = ?",
                (_now(), memory_id),
            )
        conn.commit()
        conn.close()

    def stats(self) -> Dict[str, int]:
        conn = self.store.get_connection()
        cur = conn.cursor()
        rows = cur.execute(
            """
            SELECT memory_type, COUNT(*) AS cnt
            FROM memory_entries
            WHERE status = 'active'
            GROUP BY memory_type
            """
        ).fetchall()
        audit_count = cur.execute("SELECT COUNT(*) AS cnt FROM memory_audit_log").fetchone()["cnt"]
        conn.close()
        stats = {str(row["memory_type"]): int(row["cnt"] or 0) for row in rows}
        stats["audit_logs"] = int(audit_count or 0)
        return stats
