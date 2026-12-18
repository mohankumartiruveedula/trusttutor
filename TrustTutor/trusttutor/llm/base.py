"""The LLM wrapper.

`get_llm()` returns one object with a single `generate(system, prompt)` method,
whatever the provider. Switching between Gemini, Groq and Ollama is one
setting (`LLM_PROVIDER` in `.env`).

Every call goes through three helpers shared by all providers:
  * a cache (same prompt + model + settings -> stored answer, no API call),
  * a simple rate limiter (waits so we stay under `LLM_RPM`),
  * retries with back-off when the provider answers 429 / 5xx.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass

import httpx

from trusttutor.config import settings
from trusttutor.store import db


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResult:
    text: str
    provider: str
    model: str
    cached: bool = False


class BaseLLM:
    provider = "base"

    def __init__(self, model: str):
        self.model = model
        self._lock = threading.Lock()
        self._last_call = 0.0

    # -- to be implemented by each provider ------------------------------
    def _call(self, system: str, prompt: str, temperature: float, max_tokens: int) -> str:  # pragma: no cover
        raise NotImplementedError

    # -- shared logic ------------------------------------------------------
    def cache_key(self, system: str, prompt: str, temperature: float, max_tokens: int) -> str:
        raw = json.dumps([self.provider, self.model, system, prompt, temperature, max_tokens])
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _wait_for_rate_limit(self) -> None:
        if settings.llm_rpm <= 0:
            return
        gap = 60.0 / settings.llm_rpm
        with self._lock:
            wait = self._last_call + gap - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()

    def generate(self, system: str, prompt: str, *, temperature: float | None = None,
                 max_tokens: int | None = None, use_cache: bool = True) -> LLMResult:
        temperature = settings.llm_temperature if temperature is None else temperature
        max_tokens = settings.llm_max_tokens if max_tokens is None else max_tokens
        key = self.cache_key(system, prompt, temperature, max_tokens)
        if use_cache:
            hit = db.cache_get(key)
            if hit is not None:
                return LLMResult(hit, self.provider, self.model, cached=True)

        delay = 2.0
        last_err: Exception | None = None
        for attempt in range(settings.llm_max_retries + 1):
            self._wait_for_rate_limit()
            try:
                text = self._call(system, prompt, temperature, max_tokens)
                if use_cache:
                    db.cache_put(key, self.provider, self.model, text)
                return LLMResult(text, self.provider, self.model)
            except httpx.HTTPStatusError as e:
                code = e.response.status_code
                last_err = LLMError(f"{self.provider} HTTP {code}: {e.response.text[:300]}")
                if code == 429 or code >= 500:
                    retry_after = e.response.headers.get("retry-after")
                    sleep_for = float(retry_after) if retry_after and retry_after.replace(".", "").isdigit() else delay
                    time.sleep(min(sleep_for, 60))
                    delay *= 2
                    continue
                raise last_err from e
            except (httpx.TransportError, httpx.TimeoutException) as e:
                last_err = LLMError(f"{self.provider} network error: {e}")
                time.sleep(delay)
                delay *= 2
        raise last_err or LLMError("LLM call failed")


class GeminiLLM(BaseLLM):
    provider = "gemini"

    def __init__(self, model: str, api_key: str):
        super().__init__(model)
        if not api_key:
            raise LLMError("GEMINI_API_KEY is not set. Add it to .env (get one at https://aistudio.google.com/apikey).")
        self.api_key = api_key

    def _call(self, system: str, prompt: str, temperature: float, max_tokens: int) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
        }
        r = httpx.post(url, json=body, headers={"x-goog-api-key": self.api_key}, timeout=settings.llm_timeout_s)
        r.raise_for_status()
        data = r.json()
        try:
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts).strip()
        except (KeyError, IndexError):
            reason = data.get("promptFeedback") or data.get("candidates", [{}])[0].get("finishReason")
            raise LLMError(f"Gemini returned no text ({reason})")


class GroqLLM(BaseLLM):
    provider = "groq"

    def __init__(self, model: str, api_key: str):
        super().__init__(model)
        if not api_key:
            raise LLMError("GROQ_API_KEY is not set. Add it to .env (get one at https://console.groq.com/keys).")
        self.api_key = api_key

    def _call(self, system: str, prompt: str, temperature: float, max_tokens: int) -> str:
        r = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            json={
                "model": self.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_completion_tokens": max_tokens,
            },
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=settings.llm_timeout_s,
        )
        r.raise_for_status()
        return (r.json()["choices"][0]["message"].get("content") or "").strip()


class OllamaLLM(BaseLLM):
    provider = "ollama"

    def __init__(self, model: str, url: str):
        super().__init__(model)
        self.url = url.rstrip("/")

    def _wait_for_rate_limit(self) -> None:  # local model: no rate limit needed
        return

    def _call(self, system: str, prompt: str, temperature: float, max_tokens: int) -> str:
        r = httpx.post(
            f"{self.url}/api/chat",
            json={
                "model": self.model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                "stream": False,
                "options": {"temperature": temperature, "num_predict": max_tokens},
            },
            timeout=max(settings.llm_timeout_s, 300),
        )
        r.raise_for_status()
        return (r.json().get("message", {}).get("content") or "").strip()


_instances: dict[str, BaseLLM] = {}


def get_llm(provider: str | None = None) -> BaseLLM:
    """Return the LLM for `provider` (default: LLM_PROVIDER from settings)."""
    provider = (provider or settings.llm_provider).lower()
    if provider in _instances:
        return _instances[provider]
    if provider == "gemini":
        llm: BaseLLM = GeminiLLM(settings.gemini_model, settings.gemini_api_key)
    elif provider == "groq":
        llm = GroqLLM(settings.groq_model, settings.groq_api_key)
    elif provider == "ollama":
        llm = OllamaLLM(settings.ollama_model, settings.ollama_url)
    else:
        raise LLMError(f"Unknown LLM_PROVIDER '{provider}'. Use gemini, groq or ollama.")
    _instances[provider] = llm
    return llm


def set_llm(provider: str, llm: BaseLLM) -> None:
    """Register a custom LLM object (used by tests)."""
    _instances[provider] = llm
