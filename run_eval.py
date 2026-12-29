"""Run the agent over the test set and save every answer to eval.db.

Start a new run:   python run_eval.py --model openai/gpt-oss-20b --limit 5
Continue a run:    python run_eval.py --resume 1
"""
import argparse
import hashlib
import json
import random
import sys
import time
from dataclasses import asdict

import openai

from harness import db
from harness.agent import AgentReply, FAQAgent
from harness.cases import load_cases

MAX_WAIT_SECONDS = 120  # a longer wait means the daily limit, so stop instead
MAX_ATTEMPTS = 5


class DailyLimitReached(Exception):
    """The provider asked us to wait longer than MAX_WAIT_SECONDS."""


def fingerprint(text: str) -> str:
    """A short code that changes if any character of the text changes."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def answer_with_retry(agent: FAQAgent, question: str) -> AgentReply:
    """Ask once, and retry only problems that are likely to go away."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return agent.answer(question)
        except openai.RateLimitError as error:
            wait = float(error.response.headers.get("retry-after", 30))
            if wait > MAX_WAIT_SECONDS:
                raise DailyLimitReached(f"provider asked for a {wait:.0f}s wait") from error
            reason = "rate limit"
            last_error = error
        except (openai.APIConnectionError, openai.InternalServerError) as error:
            wait = 2 ** attempt
            reason = type(error).__name__
            last_error = error
        if attempt < MAX_ATTEMPTS:
            print(f"    {reason}: waiting {wait:.0f}s (attempt {attempt}/{MAX_ATTEMPTS})")
            time.sleep(wait)
    raise last_error


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the agent over the test set.")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--model", help="start a new run with this model")
    target.add_argument("--resume", type=int, metavar="RUN_ID", help="continue a saved run")
    parser.add_argument("--prompt-version", default="v1", help="new runs only")
    parser.add_argument("--limit", type=int, help="stop after this many new answers")
    parser.add_argument("--delay", type=float, default=30, help="seconds between questions")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cases = load_cases()
    cases_hash = fingerprint(json.dumps([asdict(case) for case in cases], ensure_ascii=False))
    conn = db.connect()

    if args.resume:
        run = db.get_run(conn, args.resume)
        if run is None:
            sys.exit(f"Run {args.resume} does not exist. See: python list_runs.py")
        agent = FAQAgent(run["model"], run["prompt_version"], run["temperature"],
                         run["reasoning_effort"], max_retries=0)
        if run["prompt_hash"] != fingerprint(agent.system_prompt):
            sys.exit("The prompt or knowledge base changed since this run started. Start a new run.")
        if run["cases_hash"] != cases_hash:
            sys.exit("The test set changed since this run started. Start a new run.")
        run_id = args.resume
    else:
        agent = FAQAgent(args.model, args.prompt_version, max_retries=0)
        run_id = db.create_run(conn, agent, fingerprint(agent.system_prompt), cases_hash, len(cases))

    # Same mixed order every time, so any partial run covers all categories.
    random.Random(42).shuffle(cases)
    done = db.answered_case_ids(conn, run_id)
    pending = [case for case in cases if case.id not in done]
    batch = pending[:args.limit]
    print(f"Run {run_id}: {agent.model}, prompt {agent.prompt_version}")
    print(f"{len(done)}/{len(cases)} already answered, asking {len(batch)} now\n")

    saved = 0
    try:
        for number, case in enumerate(batch, start=1):
            reply = answer_with_retry(agent, case.question)
            db.save_answer(conn, run_id, case, reply)
            saved += 1
            check = "ok" if reply.handoff == case.expected_handoff else "WRONG"
            print(f"[{number}/{len(batch)}] {case.id} {case.category}: handoff {check}, "
                  f"{reply.latency_seconds}s, in={reply.input_tokens} "
                  f"(cached {reply.cached_tokens}), out={reply.output_tokens}, "
                  f"finish={reply.finish_reason}")
            if number < len(batch):
                time.sleep(args.delay)
    except DailyLimitReached as error:
        print(f"\nStopped, probably at the daily limit: {error}")
    except KeyboardInterrupt:
        print("\nStopped by you.")
    finally:
        conn.close()

    total = len(done) + saved
    print(f"\nRun {run_id}: {total}/{len(cases)} answers saved")
    if total < len(cases):
        print(f"Continue with: python run_eval.py --resume {run_id}")


if __name__ == "__main__":
    main()
