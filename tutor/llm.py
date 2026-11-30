"""Talks to the language model.

Any service with an OpenAI-compatible chat API works (Groq, Gemini, OpenAI,
a local Ollama): the address, key and model come from the .env file.
Tests use FakeLLM, so they never need the network, a key or the openai package.
"""
import os
from dataclasses import dataclass

SETTINGS = ["LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"]
PLACEHOLDER_KEY = "your-key-here"


class LLMError(Exception):
    """The model could not be reached, or gave no usable answer."""


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    api_key: str
    model: str

    def __repr__(self):
        # Never print the key, not even by accident in a log or an error message.
        return f"LLMConfig(base_url={self.base_url!r}, model={self.model!r}, api_key='***')"


def load_config(env=None):
    """Reads the three LLM settings. By default from the .env file and the
    environment; tests pass a plain dict instead."""
    if env is None:
        from dotenv import load_dotenv
        load_dotenv()
        env = os.environ

    values = {name: (env.get(name) or "").strip() for name in SETTINGS}

    missing = [name for name in SETTINGS if not values[name]]
    if missing:
        raise LLMError(f"Missing settings in .env: {', '.join(missing)}")

    if values["LLM_API_KEY"] == PLACEHOLDER_KEY:
        raise LLMError(
            f"LLM_API_KEY in .env is still the placeholder '{PLACEHOLDER_KEY}'. "
            "Replace it with your real key."
        )

    return LLMConfig(
        base_url=values["LLM_BASE_URL"].rstrip("/"),
        api_key=values["LLM_API_KEY"],
        model=values["LLM_MODEL"],
    )


class OpenAICompatibleLLM:
    def __init__(self, config, client=None, temperature=0.2, max_tokens=1000, timeout=30):
        """client is created from the config; tests pass a fake one instead."""
        if client is None:
            from openai import OpenAI
            client = OpenAI(base_url=config.base_url, api_key=config.api_key,
                            timeout=timeout, max_retries=2)
        self.client = client
        self.model = config.model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def complete(self, system, user):
        """Sends one system message and one user message, returns the answer text."""
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        except Exception as error:
            raise LLMError(f"The LLM request failed: {error}") from error

        text = response.choices[0].message.content if response.choices else None
        if not text or not text.strip():
            raise LLMError("The LLM returned an empty answer.")
        return text.strip()


class FakeLLM:
    """Stands in for the real model in tests: returns prepared replies in order
    (the last one repeats) and remembers every call."""

    def __init__(self, replies=("This is a fake hint.",)):
        if not replies:
            raise ValueError("FakeLLM needs at least one reply.")
        self.replies = list(replies)
        self.calls = []

    def complete(self, system, user):
        self.calls.append({"system": system, "user": user})
        index = min(len(self.calls), len(self.replies)) - 1
        return self.replies[index]


if __name__ == "__main__":
    try:
        config = load_config()
        llm = OpenAICompatibleLLM(config)
        answer = llm.complete("You are a test. Answer in one short sentence.",
                              "Say hello to a student who is learning SQL.")
    except LLMError as error:
        raise SystemExit(f"Error: {error}")
    print(f"Model: {config.model}")
    print(f"Answer: {answer}")