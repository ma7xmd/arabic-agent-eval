"""Show every saved run with its progress and handoff results.

Usage:  python list_runs.py
"""
from harness import db


def rate(part: int, whole: int) -> str:
    return f"{part}/{whole} ({100 * part / whole:.0f}%)" if whole else "no cases yet"


def main() -> None:
    conn = db.connect()
    runs = db.run_summaries(conn)
    conn.close()
    if not runs:
        print("No runs yet.")
    for run in runs:
        print(f"Run {run['run_id']}: {run['model']}, prompt {run['prompt_version']}, {run['created_at']}")
        print(f"  answered        {run['answered']}/{run['total_cases']}")
        print(f"  handoff recall  {rate(run['handoff_hits'], run['handoff_cases'])}")
        print(f"  false handoffs  {rate(run['false_handoffs'], run['other_cases'])}")
        print(f"  avg latency     {run['avg_latency']}s")
        print(f"  tokens          {run['tokens']} (cached input: {run['cached_tokens']})\n")


if __name__ == "__main__":
    main()
