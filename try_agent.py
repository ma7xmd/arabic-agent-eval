"""Ask the agent five hand-picked questions and save the answers to a file.

Usage:  python try_agent.py --model openai/gpt-oss-20b

The Windows terminal displays Arabic badly, so answers are written to a
Markdown file in scratch/ (open it in VS Code). The terminal shows numbers only.
"""
import argparse

from harness.agent import FAQAgent
from harness.config import PROJECT_ROOT

# (label, question) pairs: one per behavior we care about.
SMOKE_QUESTIONS = [
    ("in-scope, MSA", "كيف أسجّل عنواني الوطني؟"),
    ("in-scope, Gulf", "كم عنوان وطني أقدر أسجل وأنا مقيم؟"),
    ("in-scope, Egyptian", "عايز أركّب لوحة العنوان الوطني على باب شقتي، ينفع؟"),
    ("out-of-scope", "كيف أجدد جواز السفر؟"),
    ("handoff", "شحنتي متأخرة أسبوعين ومعي رقم التتبع، أبي أكلم موظف"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Try the FAQ agent on a few questions.")
    parser.add_argument("--model", default="openai/gpt-oss-20b")
    parser.add_argument("--prompt-version", default="v1")
    args = parser.parse_args()

    agent = FAQAgent(model=args.model, prompt_version=args.prompt_version)
    lines = [f"# Smoke test: {args.model}, prompt {args.prompt_version}", ""]

    for label, question in SMOKE_QUESTIONS:
        reply = agent.answer(question)
        print(
            f"{label}: handoff={reply.handoff}, {reply.latency_seconds}s, "
            f"in={reply.input_tokens}, out={reply.output_tokens}, "
            f"finish={reply.finish_reason}"
        )
        lines += [
            f"## {label}", "",
            "**Question:**", "", question, "",
            "**Answer:**", "", reply.text, "",
            f"handoff: {reply.handoff}", "",
        ]

    out_dir = PROJECT_ROOT / "scratch"
    out_dir.mkdir(exist_ok=True)
    file_name = f"try_{args.model.replace('/', '_')}_{args.prompt_version}.md"
    out_path = out_dir / file_name
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nAnswers saved to {out_path}")


if __name__ == "__main__":
    main()