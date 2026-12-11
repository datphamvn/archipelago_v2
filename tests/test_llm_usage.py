"""LLM usage per run, per attempt (`llm` in samples.jsonl) and per archipelago island, counted by the real
LLMClient against a fake Responses endpoint."""
from types import SimpleNamespace

import pytest

from conftest import METHOD_NAMES, PROBLEM, FakeEvaluator, FakeLLM
from method.config import build_method, load_config
from method.core import LLMClient
from method.core.llm import TOKEN_KEYS, add_usage, zero_usage


class FakeResponses:
    """FakeLLM's replies, with token counts that depend on the prompt and the reply."""

    def __init__(self, mode, seed):
        self.reply = FakeLLM(mode, seed=seed)

    def create(self, model, input, max_output_tokens, **sampling):
        prompt = input[-1]["content"]
        text = self.reply(prompt)
        usage = SimpleNamespace(
            input_tokens=len(prompt) // 4 + 7, input_tokens_details=SimpleNamespace(cached_tokens=3),
            output_tokens=len(text) // 4 + 20, output_tokens_details=SimpleNamespace(reasoning_tokens=20))
        return SimpleNamespace(output_text=text, status="completed", usage=usage)


@pytest.fixture
def make_client(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")

    def make(mode="ok", seed=0):
        client = LLMClient(model="fake", base_url="http://localhost:9", temperature=0.7, max_tokens=100,
                           system_prompt="s", max_concurrency=24, reasoning_effort=None)
        client._client = SimpleNamespace(responses=FakeResponses(mode, seed))
        return client
    return make


def charged(records):
    total = zero_usage()
    for rec in records:
        add_usage(total, rec["llm"])
    return total


@pytest.mark.parametrize("mode", ["ok", "flaky"])
@pytest.mark.parametrize("name", METHOD_NAMES)
def test_every_call_is_charged_to_an_attempt_or_reported_outside(make_client, name, mode):
    """EoH and FunSearch claim an attempt before generating, so they charge every call. MCTS-AHD claims after
    generating, so its last generations can find the budget used up and are reported outside attempts. ReEvo, HSEvo,
    and PartEvo make per-generation calls (reflections, harmony-search rewrites, summaries) that belong to no single
    attempt, so those are reported outside attempts too."""
    make_client()("a call in this thread before the run")
    client = make_client(mode, seed=3)
    method = build_method(load_config(name), PROBLEM, client)
    outside = method.run(FakeEvaluator(fail_rate=0.2), budget=30, verbose=False).summary["llm_usage_outside_attempts"]
    spent = charged(method.recorder.records)
    assert all(spent[k] + outside[k] == client.usage[k] for k in TOKEN_KEYS)
    assert client.usage["cached_input_tokens"] > 0 and client.usage["reasoning_tokens"] > 0
    if name in ("eoh", "funsearch"):
        assert all(v == 0 for v in outside.values())
    else:
        assert all(v >= 0 for v in outside.values())


def test_archipelago_islands_add_up_to_the_run(make_client):
    client = make_client(seed=5)
    method = build_method(load_config("archipelago", ["params.migration_interval=8"]), PROBLEM, client)
    method.run(FakeEvaluator(fail_rate=0.2), budget=90, verbose=False)
    per_island = [island["llm_usage"] for island in method.summary_extra()["islands"]]
    assert all(sum(u[k] for u in per_island) == client.usage[k] for k in TOKEN_KEYS)
    for index, usage in enumerate(per_island):
        spent = charged([r for r in method.recorder.records if r["island"] == index])
        assert usage["calls"] > 0 and all(spent[k] <= usage[k] for k in TOKEN_KEYS)


def _http_400(message):
    import httpx
    import openai
    response = httpx.Response(400, request=httpx.Request("POST", "http://localhost:9/responses"))
    return openai.BadRequestError(f"Error code: 400 - {message}", response=response, body=None)


BLOCKED = '{"error": {"code": "invalid_response", "message": "Request blocked."}}'
FLAGGED = '{"error": {"code": "invalid_prompt", "message": "Invalid prompt: your prompt was flagged"}}'


@pytest.mark.parametrize("refusal", [BLOCKED, FLAGGED])
def test_a_refused_response_is_sampled_again(make_client, monkeypatch, refusal):
    """The provider's filter refuses single responses (HTTP 400); the same prompt is sent again, as after a
    transient error, and the refusal is counted."""
    import openai
    from method.core import llm as llm_module

    monkeypatch.setattr(llm_module.time, "sleep", lambda seconds: None)
    client = make_client()
    answer, failures = client._client.responses.create, [_http_400(refusal), _http_400(refusal)]

    def create(**request):
        if failures:
            raise failures.pop()
        return answer(**request)

    client._client = SimpleNamespace(responses=SimpleNamespace(create=create))
    assert "def solve" in client("a prompt")
    assert (client.usage["calls"], client.usage["refused"], client.usage["retries"]) == (1, 2, 2)

    failures.extend(_http_400(refusal) for _ in range(client.max_retries))
    with pytest.raises(openai.BadRequestError):
        client("a prompt")   # refused every time: the error is raised
    assert client.usage["refused"] == 2 + client.max_retries and not failures


def test_another_bad_request_is_not_retried(make_client):
    import openai

    client = make_client()
    calls = []

    def create(**request):
        calls.append(request)
        raise _http_400('{"error": {"code": "context_length_exceeded", "message": "too long"}}')

    client._client = SimpleNamespace(responses=SimpleNamespace(create=create))
    with pytest.raises(openai.BadRequestError):
        client("a prompt")
    assert len(calls) == 1 and client.usage["refused"] == 0 and client.usage["retries"] == 0
