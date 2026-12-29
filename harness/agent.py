"""The agent under test: an Arabic FAQ assistant for Saudi Post (SPL) services.

The rest of the harness only uses FAQAgent.answer() and the AgentReply it
returns, so another agent can be tested by providing the same interface.
"""
import json
import time
from dataclasses import dataclass

import openai

from harness.config import AGENT_BASE_URL, PROJECT_ROOT, get_api_key

KB_PATH = PROJECT_ROOT / "data" / "knowledge_base" / "spl_faq.json"
PROMPTS_DIR = PROJECT_ROOT / "prompts"
HANDOFF_MARKER = "[HANDOFF]"


@dataclass
class AgentReply:
    """One answer from the agent, plus the metadata we will store with it."""

    text: str  # what the user sees, with the handoff marker removed
    handoff: bool  # True if the agent asked to transfer to a human
    model: str
    prompt_version: str
    latency_seconds: float
    input_tokens: int
    output_tokens: int
    finish_reason: str  # "stop" is normal; "length" means the answer was cut off
    cached_tokens: int = 0  # input tokens the provider reused from its cache


def load_knowledge_base(path=KB_PATH) -> str:
    """Read the KB file and format every entry as plain text for the prompt."""
    with open(path, encoding="utf-8") as file:
        kb = json.load(file)
    blocks = [
        f"[{entry['id']}]\nسؤال: {entry['question']}\nجواب: {entry['answer']}"
        for entry in kb["entries"]
    ]
    return "\n\n".join(blocks)


def build_system_prompt(prompt_version: str) -> str:
    """Load prompts/agent_<version>.txt and insert the knowledge base into it."""
    template_path = PROMPTS_DIR / f"agent_{prompt_version}.txt"
    template = template_path.read_text(encoding="utf-8")
    return template.replace("{knowledge_base}", load_knowledge_base())


class FAQAgent:
    """Answers one question at a time using a model on an OpenAI-compatible endpoint."""

    def __init__(
        self,
        model: str,
        prompt_version: str = "v1",
        temperature: float = 0.0,
        reasoning_effort: str = "medium",
        max_retries: int = 6,
    ):
        self.model = model
        self.prompt_version = prompt_version
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        self.system_prompt = build_system_prompt(prompt_version)
        self.client = openai.OpenAI(
            api_key=get_api_key("GROQ_API_KEY"),
            base_url=AGENT_BASE_URL,
            max_retries=max_retries,  # on rate limits, wait and retry instead of failing
        )

    def answer(self, question: str) -> AgentReply:
        start = time.perf_counter()
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": question},
            ],
            temperature=self.temperature,
            reasoning_effort=self.reasoning_effort,
            max_completion_tokens=2048,
        )
        latency = time.perf_counter() - start

        choice = response.choices[0]
        raw_text = choice.message.content or ""
        details = response.usage.prompt_tokens_details
        return AgentReply(
            text=raw_text.replace(HANDOFF_MARKER, "").strip(),
            handoff=HANDOFF_MARKER in raw_text,
            model=self.model,
            prompt_version=self.prompt_version,
            latency_seconds=round(latency, 2),
            input_tokens=response.usage.prompt_tokens,
            output_tokens=response.usage.completion_tokens,
            finish_reason=choice.finish_reason,
            cached_tokens=(details.cached_tokens or 0) if details else 0,
        )