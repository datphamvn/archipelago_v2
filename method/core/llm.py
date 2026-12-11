"""OpenAI-compatible Responses API client shared by every method: thread-safe, bounded concurrency, retried on
transient errors, usage-tracked. Settings come from the `llm:` section of the YAML config; the API key from
`OPENAI_API_KEY` (in `.env`).

Usage is also counted per thread: an attempt makes its LLM calls and its record in one thread, so the recorder can
charge each attempt what its thread used since the previous record.

A refusal by the provider is retried like a transient error: the same prompt is sent again and gives a new sample.
The provider's content filter refuses single responses, not prompts: of 16 calls with one FunSearch prompt, 15 were
answered and 1 came back after 79 s as HTTP 400 "Request blocked." (Dec 12, 2026). Without the retry one refused
response ends a run. `usage["refused"]` counts them; their tokens are not reported by the provider."""
import os
import random
import threading
import time
from pathlib import Path

import openai
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

# cached tokens are part of input_tokens, reasoning tokens part of output_tokens
TOKEN_KEYS = ("calls", "input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens")
_thread = threading.local()
# HTTP 400 bodies of a refusal: the gateway's filter ("invalid_response") and the model provider's ("invalid_prompt")
REFUSALS = ("Request blocked", "invalid_prompt")


def zero_usage() -> dict:
    return dict.fromkeys(TOKEN_KEYS, 0)


def add_usage(total: dict, counts: dict):
    for key in TOKEN_KEYS:
        total[key] += counts[key]


def thread_usage() -> dict:
    """The current thread's usage since its last `take_thread_usage`."""
    if not hasattr(_thread, "usage"):
        _thread.usage = zero_usage()
    return _thread.usage


def take_thread_usage() -> dict:
    usage = thread_usage()
    _thread.usage = zero_usage()
    return usage


class LLMClient:
    """`llm(prompt)` -> text via POST {base_url}/responses; at most `max_concurrency` requests are in flight."""

    def __init__(self, model, base_url, temperature, max_tokens, system_prompt, max_concurrency, reasoning_effort,
                 top_p=None, max_retries=6, request_timeout=900):
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set; add it to .env")
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.reasoning_effort = reasoning_effort
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt
        self.max_retries = max_retries
        self._client = openai.OpenAI(base_url=base_url, api_key=api_key, timeout=request_timeout, max_retries=0)
        self._slots = threading.BoundedSemaphore(max_concurrency)
        self._lock = threading.Lock()
        self.usage = {**zero_usage(), "retries": 0, "incomplete": 0, "refused": 0}

    def __call__(self, prompt: str, temperature=None, top_p=None, system_prompt=None) -> str:
        system = self.system_prompt if system_prompt is None else system_prompt
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        sampling = {"temperature": self.temperature if temperature is None else temperature}
        top_p = self.top_p if top_p is None else top_p
        if top_p is not None:
            sampling["top_p"] = top_p
        if self.reasoning_effort is not None:
            sampling["reasoning"] = {"effort": self.reasoning_effort}
        for attempt in range(self.max_retries):
            try:
                with self._slots:
                    r = self._client.responses.create(model=self.model, input=messages,
                                                      max_output_tokens=self.max_tokens, **sampling)
                counts = {"calls": 1, "input_tokens": r.usage.input_tokens,
                          "cached_input_tokens": r.usage.input_tokens_details.cached_tokens,
                          "output_tokens": r.usage.output_tokens,
                          "reasoning_tokens": r.usage.output_tokens_details.reasoning_tokens}
                with self._lock:
                    add_usage(self.usage, counts)
                    self.usage["incomplete"] += r.status == "incomplete"
                add_usage(thread_usage(), counts)
                return r.output_text
            except openai.APIStatusError as e:
                refused = e.status_code == 400 and any(mark in str(e) for mark in REFUSALS)
                if not refused and e.status_code < 500 and e.status_code not in (408, 409, 429):
                    raise
                error = e
                with self._lock:
                    self.usage["refused"] += refused
            except openai.APIConnectionError as e:
                error = e
            if attempt == self.max_retries - 1:
                raise error
            with self._lock:
                self.usage["retries"] += 1
            time.sleep(min(60.0, 2.0 ** attempt) * (0.5 + random.random()))
