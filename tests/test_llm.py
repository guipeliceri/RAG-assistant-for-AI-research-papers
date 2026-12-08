import pytest
import requests

from rag_papers import llm


class FakeResponse:
    def __init__(self, status, payload=None, headers=None):
        self.status_code = status
        self.ok = status < 400
        self._payload = payload
        self.headers = headers or {}

    def json(self):
        return self._payload


def test_groq_returns_content(monkeypatch):
    payload = {"choices": [{"message": {"content": " hi "}}]}
    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse(200, payload))
    assert llm.GroqLLM("key").complete("s", "u") == "hi"


@pytest.mark.parametrize("status, message", [(429, "quota"), (500, "HTTP 500")])
def test_groq_errors_never_leak_the_key(monkeypatch, status, message):
    monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse(status, {}))
    with pytest.raises(llm.LLMError) as err:
        llm.GroqLLM("secret-key").complete("s", "u")
    assert message in str(err.value)
    assert "secret-key" not in str(err.value)


def test_from_env(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert llm.from_env() is None
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setenv("LLM_MODEL", "some-model")
    assert llm.from_env().model == "some-model"


def test_repr_hides_key():
    assert "secret-key" not in repr(llm.GroqLLM("secret-key"))


@pytest.mark.parametrize("provider", list(llm.PROVIDERS))
def test_every_provider_parses_openai_format(monkeypatch, provider):
    payload = {"choices": [{"message": {"content": "ok"}}]}
    seen = {}

    def fake_post(url, **kwargs):
        seen["url"] = url
        return FakeResponse(200, payload)

    monkeypatch.setattr(requests, "post", fake_post)
    client = llm.OpenAICompatibleLLM(llm.PROVIDERS[provider], "k")
    assert client.complete("s", "u") == "ok"
    assert seen["url"] == llm.PROVIDERS[provider].url


def test_pasted_key_whitespace_is_stripped(monkeypatch):
    seen = {}

    def post(*a, headers=None, **k):
        seen.update(headers)
        return FakeResponse(200, {"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(requests, "post", post)
    llm.GroqLLM("  gsk_abc\n").complete("s", "u")
    assert seen["Authorization"] == "Bearer gsk_abc"


def _limited(message, headers=None):
    return FakeResponse(429, {"error": {"message": message}}, headers)


def test_job_waits_out_a_per_minute_limit(monkeypatch):
    replies = iter(
        [
            _limited("Rate limit on tokens per minute (TPM). Please try again in 7.5s."),
            FakeResponse(200, {"choices": [{"message": {"content": "ok"}}]}),
        ]
    )
    waits = []
    monkeypatch.setattr(requests, "post", lambda *a, **k: next(replies))
    monkeypatch.setattr(llm.time, "sleep", waits.append)
    assert llm.GroqLLM("k", max_wait=90).complete("s", "u") == "ok"
    assert waits == [8.5]


def test_per_day_limit_is_not_waited_and_is_named(monkeypatch):
    monkeypatch.setattr(
        requests,
        "post",
        lambda *a, **k: _limited("Rate limit on tokens per day (TPD). Please try again in 41m3.2s."),
    )
    monkeypatch.setattr(llm.time, "sleep", lambda s: pytest.fail("should not wait"))
    with pytest.raises(llm.LLMError, match="TPD"):
        llm.GroqLLM("k", max_wait=90).complete("s", "u")


def test_app_never_waits(monkeypatch):
    monkeypatch.setattr(requests, "post", lambda *a, **k: _limited("x", {"retry-after": "3"}))
    monkeypatch.setattr(llm.time, "sleep", lambda s: pytest.fail("should not wait"))
    with pytest.raises(llm.LLMError):
        llm.GroqLLM("k").complete("s", "u")
