"""OpenAI-compatible Responses API client shared by every method: thread-safe, bounded concurrency, retried on
transient errors, usage-tracked. Settings come from the `llm:` section of the YAML config; the API key from
`OPENAI_API_KEY` (in `.env`)."""
import os
import random
import threading
import time
from pathlib import Path

import openai
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")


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
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "retries": 0, "incomplete": 0}

    def __call__(self, prompt: str, temperature=None, top_p=None) -> str:
        messages = [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": prompt}]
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
                with self._lock:
                    self.usage["calls"] += 1
                    self.usage["input_tokens"] += r.usage.input_tokens
                    self.usage["output_tokens"] += r.usage.output_tokens
                    self.usage["incomplete"] += r.status == "incomplete"
                return r.output_text
            except openai.APIStatusError as e:
                if e.status_code < 500 and e.status_code not in (408, 409, 429):
                    raise
                error = e
            except openai.APIConnectionError as e:
                error = e
            if attempt == self.max_retries - 1:
                raise error
            with self._lock:
                self.usage["retries"] += 1
            time.sleep(min(60.0, 2.0 ** attempt) * (0.5 + random.random()))
