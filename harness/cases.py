"""Load and validate the test set in data/test_cases.jsonl.

Every script that uses the test set calls load_cases(), so a broken file
is caught before any API call is made (and before any money is spent).
"""
import json
import re
from dataclasses import dataclass, field

from harness.agent import KB_PATH
from harness.config import PROJECT_ROOT

CASES_PATH = PROJECT_ROOT / "data" / "test_cases.jsonl"

CATEGORIES = {"answer", "handoff", "out_of_scope", "not_in_kb", "privacy"}
DIALECTS = {"msa", "gulf", "egyptian"}
DIFFICULTIES = {"easy", "hard"}
TAGS = {
    "false_premise", "multi_intent", "info_vs_action", "partial_kb",
    "typo", "implicit_handoff", "near_scope",
}
REQUIRED_FIELDS = {
    "id", "category", "dialect", "difficulty",
    "question", "expected_kb_ids", "expected_notes",
}
OPTIONAL_FIELDS = {"tags"}
ID_PATTERN = re.compile(r"TC-\d{3}")


@dataclass
class EvalCase:
    """One test case: a question plus what a correct response must do."""

    id: str
    category: str
    dialect: str
    difficulty: str
    question: str
    expected_kb_ids: list[str]
    expected_notes: str
    tags: list[str] = field(default_factory=list)

    @property
    def expected_handoff(self) -> bool:
        """Derived from the category, so the two can never disagree."""
        return self.category == "handoff"


def load_kb_ids(path=KB_PATH) -> set[str]:
    """Return the set of entry IDs in the knowledge base, e.g. {'NA-01', ...}."""
    with open(path, encoding="utf-8") as file:
        return {entry["id"] for entry in json.load(file)["entries"]}


def check_case(data: dict, kb_ids: set[str]) -> list[str]:
    """Return a list of problems with one case (an empty list means it's valid)."""
    if not isinstance(data, dict):
        return ["each line must be a JSON object { ... }"]

    missing = REQUIRED_FIELDS - data.keys()
    if missing:
        return [f"missing fields: {sorted(missing)}"]

    problems = []
    unknown = data.keys() - REQUIRED_FIELDS - OPTIONAL_FIELDS
    if unknown:
        problems.append(f"unknown fields: {sorted(unknown)}")
    for name in ("id", "category", "dialect", "difficulty", "question", "expected_notes"):
        if not isinstance(data[name], str):
            problems.append(f"{name} must be text")
    for name in ("expected_kb_ids", "tags"):
        if not isinstance(data.get(name, []), list):
            problems.append(f"{name} must be a list")
    if problems:
        return problems  # the checks below assume the types are right

    if not ID_PATTERN.fullmatch(data["id"]):
        problems.append(f"bad id {data['id']!r} (expected the TC-001 format)")
    if data["category"] not in CATEGORIES:
        problems.append(f"unknown category {data['category']!r}")
    if data["dialect"] not in DIALECTS:
        problems.append(f"unknown dialect {data['dialect']!r}")
    if data["difficulty"] not in DIFFICULTIES:
        problems.append(f"unknown difficulty {data['difficulty']!r}")
    if not data["question"].strip():
        problems.append("question is empty")
    if not data["expected_notes"].strip():
        problems.append("expected_notes is empty")
    for tag in data.get("tags", []):
        if tag not in TAGS:
            problems.append(f"unknown tag {tag!r}")
    for kb_id in data["expected_kb_ids"]:
        if kb_id not in kb_ids:
            problems.append(f"expected_kb_ids: {kb_id!r} is not in the knowledge base")

    if data["category"] == "answer" and not data["expected_kb_ids"]:
        problems.append("answer cases need at least one expected_kb_id")
    if data["category"] in {"out_of_scope", "not_in_kb"} and data["expected_kb_ids"]:
        problems.append(f"{data['category']} cases must have no expected_kb_ids")
    return problems


def load_cases(path=CASES_PATH) -> list[EvalCase]:
    """Read and check every case. Raise one error that lists all problems found."""
    kb_ids = load_kb_ids()
    cases: list[EvalCase] = []
    errors: list[str] = []
    seen_ids: set[str] = set()
    seen_questions: set[str] = set()

    with open(path, encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue  # blank lines are allowed
            try:
                data = json.loads(line)
            except json.JSONDecodeError as error:
                errors.append(f"line {line_number}: invalid JSON ({error.msg})")
                continue

            problems = check_case(data, kb_ids)

            # Duplicate checks run even when the case has other problems.
            case_id = data.get("id") if isinstance(data, dict) else None
            question = data.get("question") if isinstance(data, dict) else None
            if isinstance(case_id, str):
                if case_id in seen_ids:
                    problems.append(f"duplicate id {case_id}")
                seen_ids.add(case_id)
            if isinstance(question, str):
                if question in seen_questions:
                    problems.append("duplicate question")
                seen_questions.add(question)

            if problems:
                errors += [f"line {line_number}: {problem}" for problem in problems]
            else:
                cases.append(EvalCase(**data))

    if errors:
        raise ValueError("The test set has problems:\n" + "\n".join(errors))
    return cases