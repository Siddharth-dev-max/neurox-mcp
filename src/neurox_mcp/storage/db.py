from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from neurox_mcp.models import (
    EffortLevel,
    FinalReportStatus,
    GroundingSource,
    HypothesisRecord,
    LeanVerificationResult,
    PhysicalConstant,
    PythonVerificationResult,
    SessionRecord,
    SessionState,
    SourceType,
    VerifierStatus,
    VerifierType,
    utc_now_iso,
)

DEFAULT_CACHE_TTL_SECONDS = 7 * 86400
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9_-]+")
_VERIFIER_STATUS_COLUMN: dict[VerifierType, str] = {
    VerifierType.PYTHON: "python_status",
    VerifierType.LEAN: "lean_status",
}


def _resolve_db_path(db_path: Path | str | None) -> Path | str:
    if db_path is not None and str(db_path).strip() != "":
        raw = str(db_path).strip()
        if raw == ":memory:":
            return raw
        return Path(raw).expanduser().resolve()
    env_path = os.environ.get("NEUROX_DB_PATH", "").strip()
    if env_path:
        if env_path == ":memory:":
            return env_path
        return Path(env_path).expanduser().resolve()
    return (Path.home() / ".neurox" / "sessions.db").resolve()


def _resolve_traces_dir(traces_dir: Path | str | None) -> Path:
    if traces_dir is not None and str(traces_dir).strip() != "":
        return Path(str(traces_dir).strip()).expanduser().resolve()
    env_dir = os.environ.get("NEUROX_TRACES_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser().resolve()
    return (Path.home() / ".neurox" / "traces").resolve()


class NeuroxDB:
    """Thread-safe SQLite persistence layer for Neurox sessions, grounding, runs, traces, and HTTP cache."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        traces_dir: Path | str | None = None,
    ) -> None:
        resolved_db = _resolve_db_path(db_path)
        self.db_path: Path | str = resolved_db
        self.traces_dir: Path = _resolve_traces_dir(traces_dir)
        self._lock = threading.RLock()

        if isinstance(resolved_db, Path):
            resolved_db.parent.mkdir(parents=True, exist_ok=True)

        self._conn: sqlite3.Connection | None = sqlite3.connect(
            str(resolved_db),
            check_same_thread=False,
            timeout=5.0,
        )
        self._conn.row_factory = sqlite3.Row
        self._init_connection()

    def __enter__(self) -> NeuroxDB:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("NeuroxDB connection is closed.")
        return self._conn

    def _init_connection(self) -> None:
        with self._lock:
            conn = self._require_conn()
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    goal TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    effort_level TEXT NOT NULL,
                    state TEXT NOT NULL,
                    quantitative_targets_json TEXT NOT NULL DEFAULT '{}',
                    physical_constraints_json TEXT NOT NULL DEFAULT '[]',
                    pareto_objective_json TEXT,
                    deep_discovery INTEGER NOT NULL DEFAULT 0,
                    deep_discovery_state_json TEXT NOT NULL DEFAULT '{}',
                    baseline_rev TEXT,
                    baseline_metrics_json TEXT NOT NULL DEFAULT '{}',
                    anomaly_flags_json TEXT NOT NULL DEFAULT '[]',
                    iteration_count INTEGER NOT NULL DEFAULT 0,
                    current_hypothesis_rev TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    final_status TEXT,
                    final_report_path TEXT
                );

                CREATE TABLE IF NOT EXISTS grounding_sources (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    url TEXT,
                    summary TEXT NOT NULL DEFAULT '',
                    query TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    UNIQUE(session_id, source_type, source_id),
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS grounding_constants (
                    session_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    value REAL NOT NULL,
                    unit TEXT NOT NULL,
                    uncertainty REAL NOT NULL DEFAULT 0.0,
                    source TEXT NOT NULL,
                    PRIMARY KEY(session_id, name),
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS hypotheses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    rev TEXT NOT NULL,
                    branch_id TEXT NOT NULL DEFAULT 'main',
                    title TEXT NOT NULL,
                    mechanism TEXT NOT NULL,
                    assumptions_json TEXT NOT NULL DEFAULT '[]',
                    governing_equations_json TEXT NOT NULL DEFAULT '[]',
                    python_status TEXT NOT NULL DEFAULT 'PENDING',
                    lean_status TEXT NOT NULL DEFAULT 'PENDING',
                    created_at TEXT NOT NULL,
                    UNIQUE(session_id, rev),
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS verifier_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    hypothesis_rev TEXT NOT NULL,
                    verifier_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    passed INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE,
                    FOREIGN KEY(session_id, hypothesis_rev) REFERENCES hypotheses(session_id, rev) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_verifier_runs_lookup
                    ON verifier_runs(session_id, hypothesis_rev, verifier_type, id DESC);

                CREATE INDEX IF NOT EXISTS idx_grounding_sources_session
                    ON grounding_sources(session_id, id);

                CREATE INDEX IF NOT EXISTS idx_hypotheses_session
                    ON hypotheses(session_id, id);

                CREATE TABLE IF NOT EXISTS session_modules (
                    session_id TEXT NOT NULL,
                    module_name TEXT NOT NULL,
                    path TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY(session_id, module_name),
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS trace_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    from_state TEXT,
                    to_state TEXT,
                    hypothesis_rev TEXT,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_trace_events_session
                    ON trace_events(session_id, id);

                CREATE TABLE IF NOT EXISTS http_cache (
                    cache_key TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    request_url TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL
                );
                """
            )
            existing_session_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
            }
            for col_name, col_ddl in (
                ("anomaly_flags_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("pareto_objective_json", "TEXT"),
                ("deep_discovery", "INTEGER NOT NULL DEFAULT 0"),
                ("deep_discovery_state_json", "TEXT NOT NULL DEFAULT '{}'"),
                ("baseline_rev", "TEXT"),
                ("baseline_metrics_json", "TEXT NOT NULL DEFAULT '{}'"),
            ):
                if col_name not in existing_session_cols:
                    conn.execute(f"ALTER TABLE sessions ADD COLUMN {col_name} {col_ddl}")
            conn.commit()

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                finally:
                    self._conn = None

    @staticmethod
    def _row_to_session(row: sqlite3.Row) -> SessionRecord:
        cols = set(row.keys())
        raw_flags = row["anomaly_flags_json"] if "anomaly_flags_json" in cols and row["anomaly_flags_json"] else "[]"
        raw_pareto = row["pareto_objective_json"] if "pareto_objective_json" in cols else None
        raw_dd_enabled = bool(row["deep_discovery"]) if "deep_discovery" in cols and row["deep_discovery"] is not None else False
        raw_dd_state = row["deep_discovery_state_json"] if "deep_discovery_state_json" in cols and row["deep_discovery_state_json"] else "{}"
        parsed_dd_state = json.loads(raw_dd_state)
        raw_base_rev = row["baseline_rev"] if "baseline_rev" in cols else None
        raw_base_metrics = row["baseline_metrics_json"] if "baseline_metrics_json" in cols and row["baseline_metrics_json"] else "{}"
        return SessionRecord(
            session_id=row["session_id"],
            goal=row["goal"],
            domain=row["domain"],
            effort_level=EffortLevel(row["effort_level"]),
            state=SessionState(row["state"]),
            quantitative_targets=json.loads(row["quantitative_targets_json"]),
            physical_constraints=json.loads(row["physical_constraints_json"]),
            pareto_objective=json.loads(raw_pareto) if raw_pareto else None,
            deep_discovery=raw_dd_enabled,
            deep_discovery_state=parsed_dd_state,
            min_trl=(
                int(parsed_dd_state["min_trl"])
                if isinstance(parsed_dd_state, dict) and parsed_dd_state.get("min_trl") is not None
                else None
            ),
            baseline_rev=raw_base_rev,
            baseline_metrics=json.loads(raw_base_metrics),
            anomaly_flags=json.loads(raw_flags),
            iteration_count=int(row["iteration_count"]),
            current_hypothesis_rev=row["current_hypothesis_rev"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            final_status=(
                FinalReportStatus(row["final_status"])
                if row["final_status"] is not None
                else None
            ),
            final_report_path=row["final_report_path"],
        )

    @staticmethod
    def _row_to_hypothesis(row: sqlite3.Row) -> HypothesisRecord:
        return HypothesisRecord(
            session_id=row["session_id"],
            rev=row["rev"],
            branch_id=row["branch_id"],
            title=row["title"],
            mechanism=row["mechanism"],
            assumptions=json.loads(row["assumptions_json"]),
            governing_equations=json.loads(row["governing_equations_json"]),
            python_status=VerifierStatus(row["python_status"]),
            lean_status=VerifierStatus(row["lean_status"]),
            created_at=row["created_at"],
        )

    @staticmethod
    def _row_to_verifier_run(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": int(row["id"]),
            "session_id": row["session_id"],
            "hypothesis_rev": row["hypothesis_rev"],
            "verifier_type": row["verifier_type"],
            "status": row["status"],
            "passed": bool(row["passed"]),
            "result": json.loads(row["payload_json"]),
            "created_at": row["created_at"],
        }

    def trace_path_for(self, session_id: str) -> Path:
        safe_id = _SAFE_FILENAME_RE.sub("_", session_id).strip("_") or "session"
        return self.traces_dir / f"{safe_id}.json"

    def create_session(self, session: SessionRecord) -> SessionRecord:
        with self._lock:
            conn = self._require_conn()
            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, goal, domain, effort_level, state,
                    quantitative_targets_json, physical_constraints_json,
                    pareto_objective_json, deep_discovery, deep_discovery_state_json,
                    baseline_rev, baseline_metrics_json,
                    anomaly_flags_json,
                    iteration_count, current_hypothesis_rev,
                    created_at, updated_at, final_status, final_report_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session.session_id,
                    session.goal,
                    session.domain,
                    session.effort_level.value,
                    session.state.value,
                    json.dumps(session.quantitative_targets, ensure_ascii=False),
                    json.dumps(session.physical_constraints, ensure_ascii=False),
                    (
                        json.dumps(session.pareto_objective, ensure_ascii=False)
                        if session.pareto_objective is not None
                        else None
                    ),
                    int(bool(session.deep_discovery)),
                    json.dumps(session.deep_discovery_state, ensure_ascii=False),
                    session.baseline_rev,
                    json.dumps(session.baseline_metrics, ensure_ascii=False),
                    json.dumps(session.anomaly_flags, ensure_ascii=False),
                    session.iteration_count,
                    session.current_hypothesis_rev,
                    session.created_at,
                    session.updated_at,
                    session.final_status.value if session.final_status else None,
                    session.final_report_path,
                ),
            )
            conn.commit()
            return session.model_copy(deep=True)

    def get_session(self, session_id: str) -> SessionRecord | None:
        with self._lock:
            conn = self._require_conn()
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return self._row_to_session(row) if row is not None else None

    def update_session(self, session: SessionRecord) -> SessionRecord:
        updated = session.model_copy(deep=True)
        updated.updated_at = utc_now_iso()
        with self._lock:
            conn = self._require_conn()
            cur = conn.execute(
                """
                UPDATE sessions
                SET goal = ?,
                    domain = ?,
                    effort_level = ?,
                    state = ?,
                    quantitative_targets_json = ?,
                    physical_constraints_json = ?,
                    pareto_objective_json = ?,
                    deep_discovery = ?,
                    deep_discovery_state_json = ?,
                    baseline_rev = ?,
                    baseline_metrics_json = ?,
                    anomaly_flags_json = ?,
                    iteration_count = ?,
                    current_hypothesis_rev = ?,
                    updated_at = ?,
                    final_status = ?,
                    final_report_path = ?
                WHERE session_id = ?
                """,
                (
                    updated.goal,
                    updated.domain,
                    updated.effort_level.value,
                    updated.state.value,
                    json.dumps(updated.quantitative_targets, ensure_ascii=False),
                    json.dumps(updated.physical_constraints, ensure_ascii=False),
                    (
                        json.dumps(updated.pareto_objective, ensure_ascii=False)
                        if updated.pareto_objective is not None
                        else None
                    ),
                    int(bool(updated.deep_discovery)),
                    json.dumps(updated.deep_discovery_state, ensure_ascii=False),
                    updated.baseline_rev,
                    json.dumps(updated.baseline_metrics, ensure_ascii=False),
                    json.dumps(updated.anomaly_flags, ensure_ascii=False),
                    updated.iteration_count,
                    updated.current_hypothesis_rev,
                    updated.updated_at,
                    updated.final_status.value if updated.final_status else None,
                    updated.final_report_path,
                    updated.session_id,
                ),
            )
            if cur.rowcount == 0:
                raise KeyError(f"Session not found: {updated.session_id}")
            conn.commit()
            return updated

    def save_grounding_sources(
        self,
        session_id: str,
        sources: list[GroundingSource],
    ) -> int:
        if not sources:
            return 0
        now = utc_now_iso()
        with self._lock:
            conn = self._require_conn()
            before = int(
                conn.execute(
                    "SELECT COUNT(*) FROM grounding_sources WHERE session_id = ?",
                    (session_id,),
                ).fetchone()[0]
            )
            conn.executemany(
                """
                INSERT OR IGNORE INTO grounding_sources (
                    session_id, source_type, source_id, title,
                    url, summary, query, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        session_id,
                        src.source_type.value,
                        src.source_id,
                        src.title,
                        src.url,
                        src.summary,
                        src.query,
                        json.dumps(src.metadata, ensure_ascii=False),
                        now,
                    )
                    for src in sources
                ],
            )
            after = int(
                conn.execute(
                    "SELECT COUNT(*) FROM grounding_sources WHERE session_id = ?",
                    (session_id,),
                ).fetchone()[0]
            )
            conn.commit()
            return after - before

    def get_grounding_sources(self, session_id: str) -> list[GroundingSource]:
        with self._lock:
            conn = self._require_conn()
            rows = conn.execute(
                """
                SELECT source_type, source_id, title, url, summary, query, metadata_json
                FROM grounding_sources
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()
            return [
                GroundingSource(
                    source_type=SourceType(row["source_type"]),
                    source_id=row["source_id"],
                    title=row["title"],
                    url=row["url"],
                    summary=row["summary"],
                    query=row["query"],
                    metadata=json.loads(row["metadata_json"]),
                )
                for row in rows
            ]

    def list_grounding_source_ids(self, session_id: str) -> list[str]:
        """Return deduplicated verified grounding source IDs plus built-in constants."""
        sources = self.get_grounding_sources(session_id)
        seen: set[str] = set()
        ids: list[str] = []

        def _add(val: str | None) -> None:
            if not val:
                return
            text = val.strip()
            if text and text not in seen:
                seen.add(text)
                ids.append(text)

        for src in sources:
            raw_id = src.source_id.strip()
            _add(raw_id)
            if src.source_type == SourceType.OPENALEX:
                if "openalex.org/" in raw_id:
                    _add(raw_id.rstrip("/").rsplit("/", 1)[-1])
                if isinstance(src.metadata.get("openalex_id"), str):
                    _add(src.metadata["openalex_id"])
            elif src.source_type == SourceType.ARXIV:
                # Allow both versioned (2401.12345v1) and base (2401.12345) IDs.
                base_id = re.sub(r"v\d+$", "", raw_id)
                _add(base_id)
                if isinstance(src.metadata.get("arxiv_id"), str):
                    _add(src.metadata["arxiv_id"])
            elif src.source_type == SourceType.PUBCHEM:
                cid = src.metadata.get("cid")
                if cid is not None:
                    _add(f"CID:{cid}")
                elif raw_id.isdigit():
                    _add(f"CID:{raw_id}")

        _add("NIST")
        _add("OFFLINE_MATERIALS")
        return ids

    def count_grounding_sources(self, session_id: str) -> int:
        with self._lock:
            conn = self._require_conn()
            row = conn.execute(
                "SELECT COUNT(*) FROM grounding_sources WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return int(row[0]) if row is not None else 0

    def save_constants(
        self,
        session_id: str,
        constants: list[PhysicalConstant],
    ) -> int:
        if not constants:
            return 0
        with self._lock:
            conn = self._require_conn()
            conn.executemany(
                """
                INSERT INTO grounding_constants (
                    session_id, name, symbol, value, unit, uncertainty, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id, name) DO UPDATE SET
                    symbol = excluded.symbol,
                    value = excluded.value,
                    unit = excluded.unit,
                    uncertainty = excluded.uncertainty,
                    source = excluded.source
                """,
                [
                    (
                        session_id,
                        const.name,
                        const.symbol,
                        float(const.value),
                        const.unit,
                        float(const.uncertainty),
                        const.source,
                    )
                    for const in constants
                ],
            )
            conn.commit()
            return len(constants)

    def get_constants(self, session_id: str) -> list[PhysicalConstant]:
        with self._lock:
            conn = self._require_conn()
            rows = conn.execute(
                """
                SELECT name, symbol, value, unit, uncertainty, source
                FROM grounding_constants
                WHERE session_id = ?
                ORDER BY name ASC
                """,
                (session_id,),
            ).fetchall()
            return [
                PhysicalConstant(
                    name=row["name"],
                    symbol=row["symbol"],
                    value=float(row["value"]),
                    unit=row["unit"],
                    uncertainty=float(row["uncertainty"]),
                    source=row["source"],
                )
                for row in rows
            ]

    def save_hypothesis(self, hypothesis: HypothesisRecord) -> HypothesisRecord:
        with self._lock:
            conn = self._require_conn()
            conn.execute(
                """
                INSERT INTO hypotheses (
                    session_id, rev, branch_id, title, mechanism,
                    assumptions_json, governing_equations_json,
                    python_status, lean_status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    hypothesis.session_id,
                    hypothesis.rev,
                    hypothesis.branch_id,
                    hypothesis.title,
                    hypothesis.mechanism,
                    json.dumps(hypothesis.assumptions, ensure_ascii=False),
                    json.dumps(hypothesis.governing_equations, ensure_ascii=False),
                    hypothesis.python_status.value,
                    hypothesis.lean_status.value,
                    hypothesis.created_at,
                ),
            )
            conn.commit()
            return hypothesis.model_copy(deep=True)

    def get_hypothesis(self, session_id: str, rev: str) -> HypothesisRecord | None:
        with self._lock:
            conn = self._require_conn()
            row = conn.execute(
                "SELECT * FROM hypotheses WHERE session_id = ? AND rev = ?",
                (session_id, rev),
            ).fetchone()
            return self._row_to_hypothesis(row) if row is not None else None

    def list_hypotheses(self, session_id: str) -> list[HypothesisRecord]:
        with self._lock:
            conn = self._require_conn()
            rows = conn.execute(
                "SELECT * FROM hypotheses WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
            return [self._row_to_hypothesis(row) for row in rows]

    def update_hypothesis_verifier_status(
        self,
        session_id: str,
        rev: str,
        verifier_type: VerifierType,
        status: VerifierStatus,
    ) -> HypothesisRecord:
        column = _VERIFIER_STATUS_COLUMN[verifier_type]
        with self._lock:
            conn = self._require_conn()
            cur = conn.execute(
                f"UPDATE hypotheses SET {column} = ? WHERE session_id = ? AND rev = ?",
                (status.value, session_id, rev),
            )
            if cur.rowcount == 0:
                raise KeyError(
                    f"Hypothesis not found for session={session_id}, rev={rev}"
                )
            conn.commit()
            row = conn.execute(
                "SELECT * FROM hypotheses WHERE session_id = ? AND rev = ?",
                (session_id, rev),
            ).fetchone()
            assert row is not None
            return self._row_to_hypothesis(row)

    def record_verifier_run(
        self,
        session_id: str,
        hypothesis_rev: str,
        verifier_type: VerifierType,
        result: PythonVerificationResult | LeanVerificationResult,
    ) -> int:
        now = utc_now_iso()
        with self._lock:
            conn = self._require_conn()
            cur = conn.execute(
                """
                INSERT INTO verifier_runs (
                    session_id, hypothesis_rev, verifier_type,
                    status, passed, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    hypothesis_rev,
                    verifier_type.value,
                    result.status.value,
                    int(bool(result.passed)),
                    result.model_dump_json(),
                    now,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def get_verifier_runs(
        self,
        session_id: str,
        hypothesis_rev: str | None = None,
        verifier_type: VerifierType | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["session_id = ?"]
        params: list[Any] = [session_id]
        if hypothesis_rev is not None:
            clauses.append("hypothesis_rev = ?")
            params.append(hypothesis_rev)
        if verifier_type is not None:
            clauses.append("verifier_type = ?")
            params.append(verifier_type.value)
        sql = (
            "SELECT * FROM verifier_runs WHERE "
            + " AND ".join(clauses)
            + " ORDER BY id ASC"
        )
        with self._lock:
            conn = self._require_conn()
            rows = conn.execute(sql, tuple(params)).fetchall()
            return [self._row_to_verifier_run(row) for row in rows]

    def get_latest_verifier_run(
        self,
        session_id: str,
        hypothesis_rev: str,
        verifier_type: VerifierType,
    ) -> dict[str, Any] | None:
        with self._lock:
            conn = self._require_conn()
            row = conn.execute(
                """
                SELECT * FROM verifier_runs
                WHERE session_id = ? AND hypothesis_rev = ? AND verifier_type = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (session_id, hypothesis_rev, verifier_type.value),
            ).fetchone()
            return self._row_to_verifier_run(row) if row is not None else None

    def log_trace_event(
        self,
        session_id: str,
        event_type: str,
        *,
        from_state: SessionState | str | None = None,
        to_state: SessionState | str | None = None,
        hypothesis_rev: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> int:
        from_val = (
            from_state.value if isinstance(from_state, SessionState) else from_state
        )
        to_val = to_state.value if isinstance(to_state, SessionState) else to_state
        now = utc_now_iso()
        with self._lock:
            conn = self._require_conn()
            cur = conn.execute(
                """
                INSERT INTO trace_events (
                    session_id, event_type, from_state, to_state,
                    hypothesis_rev, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    event_type,
                    from_val,
                    to_val,
                    hypothesis_rev,
                    json.dumps(payload or {}, ensure_ascii=False),
                    now,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def get_trace_events(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._require_conn()
            rows = conn.execute(
                """
                SELECT id, session_id, event_type, from_state, to_state,
                       hypothesis_rev, payload_json, created_at
                FROM trace_events
                WHERE session_id = ?
                ORDER BY id ASC
                """,
                (session_id,),
            ).fetchall()
            return [
                {
                    "id": int(row["id"]),
                    "session_id": row["session_id"],
                    "event_type": row["event_type"],
                    "from_state": row["from_state"],
                    "to_state": row["to_state"],
                    "hypothesis_rev": row["hypothesis_rev"],
                    "payload": json.loads(row["payload_json"]),
                    "created_at": row["created_at"],
                }
                for row in rows
            ]

    def cache_get(self, cache_key: str) -> dict[str, Any] | list[Any] | None:
        now = time.time()
        with self._lock:
            conn = self._require_conn()
            row = conn.execute(
                "SELECT response_json, expires_at FROM http_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if row is None:
                return None
            if float(row["expires_at"]) <= now:
                conn.execute("DELETE FROM http_cache WHERE cache_key = ?", (cache_key,))
                conn.commit()
                return None
            try:
                data = json.loads(row["response_json"])
            except json.JSONDecodeError:
                conn.execute("DELETE FROM http_cache WHERE cache_key = ?", (cache_key,))
                conn.commit()
                return None
            if isinstance(data, (dict, list)):
                return data
            return None

    def cache_set(
        self,
        cache_key: str,
        source: str,
        request_url: str,
        response_data: Any,
        ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
    ) -> None:
        now = time.time()
        expires_at = now + max(0, int(ttl_seconds))
        serialized = json.dumps(response_data, ensure_ascii=False)
        with self._lock:
            conn = self._require_conn()
            conn.execute(
                """
                INSERT INTO http_cache (
                    cache_key, source, request_url, response_json, created_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    source = excluded.source,
                    request_url = excluded.request_url,
                    response_json = excluded.response_json,
                    created_at = excluded.created_at,
                    expires_at = excluded.expires_at
                """,
                (cache_key, source, request_url, serialized, now, expires_at),
            )
            conn.commit()

    def save_session_module(
        self,
        session_id: str,
        module_name: str,
        path: str,
        sha256: str,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._lock:
            conn = self._require_conn()
            conn.execute(
                """
                INSERT INTO session_modules (session_id, module_name, path, sha256, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(session_id, module_name) DO UPDATE SET
                    path = excluded.path,
                    sha256 = excluded.sha256,
                    created_at = excluded.created_at
                """,
                (session_id, module_name, path, sha256, now),
            )
            conn.commit()
            return {
                "session_id": session_id,
                "module_name": module_name,
                "path": path,
                "sha256": sha256,
                "created_at": now,
            }

    def list_session_modules(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._require_conn()
            rows = conn.execute(
                """
                SELECT session_id, module_name, path, sha256, created_at
                FROM session_modules
                WHERE session_id = ?
                ORDER BY module_name ASC
                """,
                (session_id,),
            ).fetchall()
            return [
                {
                    "session_id": row["session_id"],
                    "module_name": row["module_name"],
                    "path": row["path"],
                    "sha256": row["sha256"],
                    "created_at": row["created_at"],
                }
                for row in rows
            ]

    def get_latest_python_runs_by_rev(self, session_id: str) -> dict[str, dict[str, Any]]:
        """Fetch the latest Python verifier run per revision in a single SQL query."""
        with self._lock:
            conn = self._require_conn()
            rows = conn.execute(
                """
                SELECT vr.*
                FROM verifier_runs vr
                INNER JOIN (
                    SELECT hypothesis_rev, MAX(id) AS max_id
                    FROM verifier_runs
                    WHERE session_id = ? AND verifier_type = ?
                    GROUP BY hypothesis_rev
                ) latest ON vr.id = latest.max_id
                """,
                (session_id, VerifierType.PYTHON.value),
            ).fetchall()
            return {
                row["hypothesis_rev"]: self._row_to_verifier_run(row)
                for row in rows
            }

    def export_session_trace(
        self,
        session_id: str,
        *,
        summary_markdown: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        with self._lock:
            session = self.get_session(session_id)
            if session is None:
                raise KeyError(f"Session not found: {session_id}")
            payload: dict[str, Any] = {
                "session": session.model_dump(mode="json"),
                "exported_at": utc_now_iso(),
                "grounding_sources": [
                    s.model_dump(mode="json")
                    for s in self.get_grounding_sources(session_id)
                ],
                "constants": [
                    c.model_dump(mode="json") for c in self.get_constants(session_id)
                ],
                "session_modules": self.list_session_modules(session_id),
                "hypotheses": [
                    h.model_dump(mode="json") for h in self.list_hypotheses(session_id)
                ],
                "verifier_runs": self.get_verifier_runs(session_id),
                "trace_events": self.get_trace_events(session_id),
            }
            if summary_markdown is not None:
                payload["summary_markdown"] = summary_markdown
            if extra is not None:
                payload["finalization"] = extra
                for key in (
                    "certification_label",
                    "validation_scope",
                    "open_physical_risks",
                    "honesty_flags",
                    "bom_checks",
                    "loss_budget_checks",
                    "envelope_checks",
                    "material_trl_records",
                    "trl_fallback_comparison",
                ):
                    if extra.get(key):
                        payload[key] = extra[key]
            ds_meta = session.deep_discovery_state or {}
            if ds_meta.get("negative_results"):
                payload["negative_results"] = ds_meta["negative_results"]
            if ds_meta.get("novelty_audit_records"):
                payload["novelty_audit_records"] = ds_meta["novelty_audit_records"]
            if ds_meta.get("two_phase_discovery"):
                payload["discovery_phase"] = ds_meta.get("discovery_phase")
            if ds_meta.get("achieved_novelty_tier") is not None:
                payload["achieved_novelty_tier"] = ds_meta.get("achieved_novelty_tier")

        self.traces_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.trace_path_for(session_id)
        tmp_path = out_path.with_suffix(f".json.{threading.get_ident()}.tmp")
        tmp_path.write_text(
            json.dumps(payload, separators=(",", ":"), ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp_path, out_path)
        return out_path
