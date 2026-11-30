from types import SimpleNamespace

import pytest

from tutor.llm import FakeLLM, LLMConfig, LLMError, OpenAICompatibleLLM, load_config

GOOD_ENV = {
    "LLM_BASE_URL": "https://api.example.com/v1",
    "LLM_API_KEY": "secret-123",
    "LLM_MODEL": "some-model",
}
CONFIG = LLMConfig("https://api.example.com/v1", "secret-123", "some-model")


class FakeCompletions:
    """Pretends to be client.chat.completions of the openai package."""

    def __init__(self, content="A hint.", error=None, no_choices=False):
        self.content = content
        self.error = error
        self.no_choices = no_choices
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        if self.error:
            raise self.error
        if self.no_choices:
            return SimpleNamespace(choices=[])
        message = SimpleNamespace(content=self.content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def make_llm(**completion_options):
    completions = FakeCompletions(**completion_options)
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    return OpenAICompatibleLLM(CONFIG, client=client), completions


# --- load_config ---

def test_load_config_reads_all_settings():
    assert load_config(GOOD_ENV) == CONFIG


def test_load_config_strips_spaces_and_trailing_slash():
    env = {"LLM_BASE_URL": " https://api.example.com/v1/ ",
           "LLM_API_KEY": " secret-123\n", "LLM_MODEL": "some-model "}
    assert load_config(env) == CONFIG


def test_load_config_names_every_missing_setting():
    with pytest.raises(LLMError, match="Missing settings in .env: LLM_BASE_URL, LLM_MODEL"):
        load_config({"LLM_API_KEY": "secret-123"})


def test_empty_setting_counts_as_missing():
    env = dict(GOOD_ENV, LLM_API_KEY="   ")
    with pytest.raises(LLMError, match="LLM_API_KEY"):
        load_config(env)


def test_placeholder_key_is_rejected():
    env = dict(GOOD_ENV, LLM_API_KEY="your-key-here")
    with pytest.raises(LLMError, match="placeholder"):
        load_config(env)


def test_repr_hides_the_key():
    text = repr(CONFIG)
    assert "secret-123" not in text
    assert "some-model" in text


# --- OpenAICompatibleLLM ---

def test_complete_sends_model_messages_and_settings():
    llm, completions = make_llm()
    llm.complete("You are a tutor.", "Help me.")
    assert completions.kwargs == {
        "model": "some-model",
        "messages": [
            {"role": "system", "content": "You are a tutor."},
            {"role": "user", "content": "Help me."},
        ],
        "temperature": 0.2,
        "max_tokens": 1000,
    }


def test_complete_returns_stripped_text():
    llm, _ = make_llm(content="  Look at the JOIN type.\n")
    assert llm.complete("s", "u") == "Look at the JOIN type."


@pytest.mark.parametrize("content", [None, "", "   \n"])
def test_empty_answer_raises(content):
    llm, _ = make_llm(content=content)
    with pytest.raises(LLMError, match="empty answer"):
        llm.complete("s", "u")


def test_no_choices_raises():
    llm, _ = make_llm(no_choices=True)
    with pytest.raises(LLMError, match="empty answer"):
        llm.complete("s", "u")


def test_client_error_becomes_llm_error():
    original = TimeoutError("timed out")
    llm, _ = make_llm(error=original)
    with pytest.raises(LLMError, match="The LLM request failed: timed out") as info:
        llm.complete("s", "u")
    assert info.value.__cause__ is original


# --- FakeLLM ---

def test_fake_llm_returns_replies_in_order_and_repeats_the_last():
    llm = FakeLLM(["first", "second"])
    assert [llm.complete("s", "u") for _ in range(3)] == ["first", "second", "second"]


def test_fake_llm_remembers_calls():
    llm = FakeLLM()
    assert llm.complete("system text", "user text") == "This is a fake hint."
    assert llm.calls == [{"system": "system text", "user": "user text"}]


def test_fake_llm_needs_a_reply():
    with pytest.raises(ValueError):
        FakeLLM([])