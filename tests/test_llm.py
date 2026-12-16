"""Groq client usage and retry accounting against a local SDK-shaped stub."""

from types import SimpleNamespace
import json
import time
import threading
import httpx
import groq
import pytest
from groq import APIStatusError

from solution.config import Settings
from solution.llm import GroqLLM, LLMCallError
from solution.models import TriageIssue, TriageOutput


class GroqStub:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def with_options(self, **kwargs):
        return self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        result = next(self.responses)
        if isinstance(result, Exception):
            raise result
        return result


def _response(content, input_tokens, output_tokens):
    return SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=input_tokens, completion_tokens=output_tokens),
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
    )


def _triage_json():
    return TriageOutput(solvable_by_ai=True, reason="Routine support request.", is_clear=True,
                        missing_information=[], suggested_rewrite=None, module="other",
                        issues=[TriageIssue(summary="one issue", search_query="a general issue")]).model_dump_json()


def test_retries_invalid_json_and_accounts_usage_from_both_attempts():
    settings = Settings("test-key", "openai/gpt-oss-20b", 0.17, 0.36, 10, 8000, 8, False, "")
    stub = GroqStub([_response("not-json", 20, 10), _response(_triage_json(), 30, 15)])
    llm = GroqLLM(settings, client=stub)
    llm.reserve_ticket(100)
    result = llm.complete(stage="triage", system_prompt="sys", user_prompt="user",
                          response_model=TriageOutput)
    usage = llm.usage_snapshot()
    assert result.solvable_by_ai is True
    assert (usage.input_tokens, usage.output_tokens) == (50, 25)
    assert abs(usage.cost_usd - (50 * 0.17 + 25 * 0.36) / 1_000_000) < 1e-12
    assert len(stub.calls) == 2
    request = stub.calls[0]
    assert request["temperature"] == 0
    assert request["reasoning_effort"] == "low"
    assert request["reasoning_format"] == "hidden"
    assert request["response_format"]["json_schema"]["strict"] is True


def test_retries_groq_invalid_schema_400_once():
    settings = Settings("test-key", "openai/gpt-oss-20b", 0.17, 0.36, 10, 8000, 8, False, "")
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(400, request=request)
    invalid = APIStatusError(
        "Generated JSON does not match the expected schema. Please adjust your prompt.",
        response=response,
        body={"error": {"message": "Generated JSON does not match the expected schema."}},
    )
    stub = GroqStub([invalid, _response(_triage_json(), 30, 15)])
    llm = GroqLLM(settings, client=stub)
    llm.reserve_ticket(100)
    result = llm.complete(stage="triage", system_prompt="sys", user_prompt="user",
                          response_model=TriageOutput)
    assert result.solvable_by_ai is True
    assert len(stub.calls) == 2
    assert stub.calls[0]["response_format"]["type"] == "json_schema"
    assert stub.calls[1]["response_format"] == {"type": "json_object"}


def test_triage_repairs_empty_issues_and_overlong_reason_logs_only_schema_diagnostics(caplog):
    from solution.models import Ticket
    from solution.pipeline import _repair_triage_response

    settings = Settings("test-key", "openai/gpt-oss-20b", 0.17, 0.36, 10, 8000, 8, False, "")
    raw = {"solvable_by_ai": True, "reason": "R" * 450, "is_clear": False,
           "missing_information": [], "suggested_rewrite": None, "module": "other", "issues": []}
    stub = GroqStub([_response(json.dumps(raw), 40, 12)])
    llm = GroqLLM(settings, client=stub)
    llm.reserve_ticket(100)
    ticket = Ticket(ticket_id="T-98765", created_at="2026-01-01T00:00:00Z", client_id="C-TEST",
                    subject="It is not working", description="It is not working.")
    with caplog.at_level("WARNING", logger="solution.llm"):
        result = llm.complete(stage="triage", system_prompt="sys", user_prompt="user",
                              response_model=TriageOutput,
                              response_repair=lambda value: _repair_triage_response(value, ticket))
    assert len(result.issues) == 1
    assert len(result.reason) == 400
    assert result.issues[0].search_query == "It is not working It is not working."
    assert "\"field\":\"issues\",\"type\":\"value_error\"" in caplog.text
    assert "\"field\":\"reason\",\"type\":\"string_too_long\"" in caplog.text
    assert "It is not working" not in caplog.text
    assert len(stub.calls) == 1


def test_triage_repair_truncates_unbounded_issue_fields():
    from solution.models import Ticket
    from solution.pipeline import _repair_triage_response

    settings = Settings("test-key", "openai/gpt-oss-20b", 0.17, 0.36, 10, 8000, 8, False, "")
    raw = {"solvable_by_ai": True, "reason": "Routine request.", "is_clear": True,
           "missing_information": [], "suggested_rewrite": None, "module": "other",
           "issues": [{"summary": "S" * 500, "search_query": "Q" * 2000}]}
    stub = GroqStub([_response(json.dumps(raw), 40, 12)])
    llm = GroqLLM(settings, client=stub)
    llm.reserve_ticket(100)
    ticket = Ticket(ticket_id="T-98765", created_at="2026-01-01T00:00:00Z", client_id="C-TEST",
                    subject="Synthetic issue", description="Synthetic details.")
    result = llm.complete(stage="triage", system_prompt="sys", user_prompt="user",
                          response_model=TriageOutput,
                          response_repair=lambda value: _repair_triage_response(value, ticket))
    assert len(result.issues[0].summary) == 300
    assert len(result.issues[0].search_query) == 1200
    assert len(stub.calls) == 1


def test_groq_sdk_retries_are_disabled(monkeypatch):
    settings = Settings("test-key", "openai/gpt-oss-20b", 0.17, 0.36, 10, 8000, 8, False, "")
    captured = {}

    def fake_groq(**kwargs):
        captured.update(kwargs)
        return GroqStub([])

    monkeypatch.setattr(groq, "Groq", fake_groq)
    GroqLLM(settings)
    assert captured["max_retries"] == 0


def test_sdk_call_is_bounded_by_the_ticket_deadline():
    settings = Settings("test-key", "openai/gpt-oss-20b", 0.17, 0.36, 10, 8000, 8, False, "")
    finished = threading.Event()

    class SlowStub(GroqStub):
        def create(self, **kwargs):
            self.calls.append(kwargs)
            time.sleep(0.5)
            finished.set()
            return _response(_triage_json(), 1, 1)

    stub = SlowStub([])
    llm = GroqLLM(settings, client=stub)
    llm.reserve_ticket(100)
    started = time.monotonic()
    with pytest.raises(LLMCallError) as error:
        llm.complete(stage="triage", system_prompt="sys", user_prompt="user",
                     response_model=TriageOutput, deadline=started + 0.3)
    elapsed = time.monotonic() - started
    assert elapsed < 0.45
    assert error.value.code == "provider_timeout"
    assert error.value.stage == "triage"
    assert error.value.attempts == 1
    assert finished.wait(timeout=0.7)
