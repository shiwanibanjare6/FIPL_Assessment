"""Groq strict JSON-schema shape checks without provider calls."""

from solution.llm import strict_json_schema
from solution.models import JudgeOutput, TriageOutput


def _check_closed_required_objects(node):
    if isinstance(node, list):
        for item in node:
            _check_closed_required_objects(item)
    elif isinstance(node, dict):
        if node.get("type") == "object":
            assert node.get("additionalProperties") is False
            assert set(node.get("required", [])) == set(node.get("properties", {}))
        for value in node.values():
            _check_closed_required_objects(value)


def test_groq_triage_and_judge_schemas_are_strictly_closed():
    _check_closed_required_objects(strict_json_schema(TriageOutput))
    _check_closed_required_objects(strict_json_schema(JudgeOutput))


def test_nullable_rewrite_allows_null():
    schema = strict_json_schema(TriageOutput)
    rewrite = schema["properties"]["suggested_rewrite"]
    assert any("null" in branch.get("type", []) for branch in rewrite["anyOf"])
