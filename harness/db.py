"""SQLite storage: one row per run, and one row per answer.

All SQL for storing and reading runs lives here, so the scripts
never need to know how the data is laid out.
"""
import sqlite3
from datetime import datetime, timezone

from harness.agent import AgentReply
from harness.cases import EvalCase
from harness.config import PROJECT_ROOT

DB_PATH = PROJECT_ROOT / "eval.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id           INTEGER PRIMARY KEY,
    created_at       TEXT NOT NULL,
    model            TEXT NOT NULL,
    prompt_version   TEXT NOT NULL,
    temperature      REAL NOT NULL,
    reasoning_effort TEXT NOT NULL,
    prompt_hash      TEXT NOT NULL,
    cases_hash       TEXT NOT NULL,
    total_cases      INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS answers (
    run_id           INTEGER NOT NULL REFERENCES runs(run_id),
    case_id          TEXT NOT NULL,
    category         TEXT NOT NULL,
    dialect          TEXT NOT NULL,
    difficulty       TEXT NOT NULL,
    question         TEXT NOT NULL,
    expected_handoff INTEGER NOT NULL,
    answer           TEXT NOT NULL,
    handoff          INTEGER NOT NULL,
    latency_seconds  REAL NOT NULL,
    input_tokens     INTEGER NOT NULL,
    cached_tokens    INTEGER NOT NULL,
    output_tokens    INTEGER NOT NULL,
    finish_reason    TEXT NOT NULL,
    created_at       TEXT NOT NULL,
    PRIMARY KEY (run_id, case_id)
);
"""


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path=DB_PATH) -> sqlite3.Connection:
    """Open the database, creating the file and tables if they don't exist."""
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row  # lets us write row["model"], not row[2]
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn


def create_run(conn, agent, prompt_hash: str, cases_hash: str, total_cases: int) -> int:
    """Save the settings of a new run and return its ID."""
    with conn:
        cursor = conn.execute(
            """
            INSERT INTO runs (created_at, model, prompt_version, temperature,
                              reasoning_effort, prompt_hash, cases_hash, total_cases)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (now_utc(), agent.model, agent.prompt_version, agent.temperature,
             agent.reasoning_effort, prompt_hash, cases_hash, total_cases),
        )
    return cursor.lastrowid


def get_run(conn, run_id: int) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()


def answered_case_ids(conn, run_id: int) -> set[str]:
    rows = conn.execute("SELECT case_id FROM answers WHERE run_id = ?", (run_id,))
    return {row["case_id"] for row in rows}


def save_answer(conn, run_id: int, case: EvalCase, reply: AgentReply) -> None:
    """Save one answer. It is on disk as soon as this function returns."""
    with conn:
        conn.execute(
            """
            INSERT INTO answers (run_id, case_id, category, dialect, difficulty,
                                 question, expected_handoff, answer, handoff,
                                 latency_seconds, input_tokens, cached_tokens,
                                 output_tokens, finish_reason, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (run_id, case.id, case.category, case.dialect, case.difficulty,
             case.question, case.expected_handoff, reply.text, reply.handoff,
             reply.latency_seconds, reply.input_tokens, reply.cached_tokens,
             reply.output_tokens, reply.finish_reason, now_utc()),
        )


def run_summaries(conn) -> list[sqlite3.Row]:
    """One row per run: progress, handoff counts, speed and tokens."""
    return conn.execute(
        """
        SELECT r.run_id, r.created_at, r.model, r.prompt_version, r.total_cases,
               COUNT(a.case_id)                                        AS answered,
               COALESCE(SUM(a.expected_handoff = 1), 0)                AS handoff_cases,
               COALESCE(SUM(a.expected_handoff = 1 AND a.handoff = 1), 0) AS handoff_hits,
               COALESCE(SUM(a.expected_handoff = 0), 0)                AS other_cases,
               COALESCE(SUM(a.expected_handoff = 0 AND a.handoff = 1), 0) AS false_handoffs,
               ROUND(AVG(a.latency_seconds), 2)                        AS avg_latency,
               COALESCE(SUM(a.input_tokens + a.output_tokens), 0)      AS tokens,
               COALESCE(SUM(a.cached_tokens), 0)                       AS cached_tokens
        FROM runs AS r
        LEFT JOIN answers AS a ON a.run_id = r.run_id
        GROUP BY r.run_id
        ORDER BY r.run_id
        """
    ).fetchall()
