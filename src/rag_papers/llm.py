"""LLM providers behind one small interface, so the provider can be swapped.

Groq, OpenRouter and Gemini all expose an OpenAI-compatible chat endpoint, so
one client covers the three.
"""

import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Protocol

import requests


class LLMError(RuntimeError):
    """The provider failed: network, quota, or a malformed answer."""


class LLM(Protocol):
    model: str

    def complete(self, system: str, user: str) -> str: ...


@dataclass(frozen=True)
class Provider:
    name: str
    url: str
    default_model: str
    key_url: str


# Default models are free-tier at the time of writing; free model lists change
# often, so the app lets the user override them.
PROVIDERS = {
    "groq": Provider(
        "Groq",
        "https://api.groq.com/openai/v1/chat/completions",
        "openai/gpt-oss-20b",
        "https://console.groq.com/keys",
    ),
    "openrouter": Provider(
        "OpenRouter",
        "https://openrouter.ai/api/v1/chat/completions",
        "openai/gpt-oss-20b:free",
        "https://openrouter.ai/settings/keys",
    ),
    "gemini": Provider(
        "Gemini",
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "gemini-2.5-flash",
        "https://aistudio.google.com/apikey",
    ),
}
DEFAULT_MODEL = PROVIDERS["groq"].default_model
# The daily job waits out a per-minute limit; a per-day limit is not worth waiting for.
JOB_MAX_WAIT = 90.0
RATE_LIMIT_RETRIES = 4

log = logging.getLogger(__name__)


def _retry_after(response) -> float | None:
    """Seconds the provider asks us to wait, from the Retry-After header or Groq's message."""
    header = (getattr(response, "headers", None) or {}).get("retry-after", "")
    try:
        return float(header)
    except ValueError:
        pass
    match = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", _limit_message(response))
    if match:
        return int(match.group(1) or 0) * 60 + float(match.group(2))
    return None


def _limit_message(response) -> str:
    try:
        return str(response.json().get("error", {}).get("message", ""))[:300]
    except (ValueError, AttributeError):
        return ""


def _limit_kind(response) -> str:
    message = _limit_message(response)
    match = re.search(r"\((TPM|TPD|RPM|RPD)\)", message)
    return match.group(1) if match else ""


class OpenAICompatibleLLM:
    def __init__(
        self,
        provider: Provider,
        api_key: str,
        model: str | None = None,
        timeout: float = 60,
        max_wait: float = 0,
    ):
        self.provider = provider
        # 0 in the app (never keep a user waiting); the job waits out short per-minute limits.
        self.max_wait = max_wait
        # Pasted keys often carry a stray space or newline, which the provider rejects with 401.
        self._api_key = api_key.strip()
        self.model = model or provider.default_model
        self.timeout = timeout

    def __repr__(self) -> str:
        # Keep the key out of tracebacks and debug output.
        return f"{type(self).__name__}(provider={self.provider.name!r}, model={self.model!r})"

    def complete(self, system: str, user: str) -> str:
        for _ in range(RATE_LIMIT_RETRIES):
            response = self._post(system, user)
            if response.status_code != 429:
                return self._content(response)
            wait = _retry_after(response)
            if not self.max_wait or wait is None or wait > self.max_wait:
                break
            log.info(
                "%s rate limit (%s), waiting %.0f s",
                self.provider.name,
                _limit_kind(response) or "?",
                wait,
            )
            time.sleep(wait + 1)
        kind = _limit_kind(response)
        raise LLMError(f"{self.provider.name} quota exceeded (HTTP 429{', ' + kind if kind else ''})")

    def _post(self, system: str, user: str):
        try:
            response = requests.post(
                self.provider.url,
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={
                    "model": self.model,
                    "temperature": 0,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                },
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise LLMError(f"{self.provider.name} request failed: {type(exc).__name__}") from None
        return response

    def _content(self, response) -> str:
        if response.status_code in (401, 403):
            raise LLMError(f"{self.provider.name} rejected the API key (HTTP {response.status_code})")
        if not response.ok:
            # Never include the request (it carries the key) in the error.
            raise LLMError(f"{self.provider.name} HTTP {response.status_code}")
        try:
            return response.json()["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, ValueError, AttributeError):
            raise LLMError(f"{self.provider.name} returned a malformed response") from None


class GroqLLM(OpenAICompatibleLLM):
    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        timeout: float = 60,
        max_wait: float = 0,
    ):
        super().__init__(PROVIDERS["groq"], api_key, model, timeout, max_wait)


def from_env(model: str | None = None) -> LLM | None:
    """The job's own provider, configured from environment variables."""
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        return None
    return GroqLLM(
        key,
        model=model or os.environ.get("LLM_MODEL", DEFAULT_MODEL),
        max_wait=JOB_MAX_WAIT,
    )
