"""Smoke test: confirm both API keys work.

It only lists the available models, which costs nothing.
Run from the project root:  python check_setup.py
"""
import anthropic
import openai

from harness.config import AGENT_BASE_URL, get_api_key


def print_models(provider: str, model_ids: list[str]) -> None:
    print(f"{provider} OK - {len(model_ids)} models available:")
    for model_id in sorted(model_ids):
        print(f"  - {model_id}")


def check_groq() -> None:
    client = openai.OpenAI(
        api_key=get_api_key("GROQ_API_KEY"),
        base_url=AGENT_BASE_URL,
    )
    model_ids = [model.id for model in client.models.list()]
    print_models("Groq", model_ids)


def check_anthropic() -> None:
    client = anthropic.Anthropic(api_key=get_api_key("ANTHROPIC_API_KEY"))
    model_ids = [model.id for model in client.models.list()]
    print_models("Anthropic", model_ids)


if __name__ == "__main__":
    for provider, check in [("Groq", check_groq), ("Anthropic", check_anthropic)]:
        try:
            check()
        except Exception as error:
            print(f"{provider} FAILED - {type(error).__name__}: {error}")