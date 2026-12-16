"""JSONL predict contract tests with no API key or embedding model access."""

import json
import time
from jsonschema import validate

from solution import __main__ as cli


class SearchStub:
    def __init__(self, *args, **kwargs):
        pass


def test_predict_writes_one_schema_shaped_line_after_bad_input(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "HybridSearch", SearchStub)
    monkeypatch.setattr(cli, "GroqLLM", lambda settings: (_ for _ in ()).throw(RuntimeError("offline")))
    ticket_id = f"T-{time.time_ns() % 100000:05d}"
    broken_id = f"T-{(time.time_ns() + 1) % 100000:05d}"
    valid = {"ticket_id": ticket_id, "created_at": "2026-01-01T00:00:00Z", "client_id": "C-TEST",
             "subject": "Synthetic request", "description": "Synthetic text for the CLI test."}
    input_file = tmp_path / "input.jsonl"
    output_file = tmp_path / "output.jsonl"
    input_file.write_text(json.dumps(valid) + "\n" +
                          '{"ticket_id":"' + broken_id + '", not-json}\n', encoding="utf-8")
    assert cli._run_predict(str(input_file), str(output_file)) == 0
    output = [json.loads(line) for line in output_file.read_text(encoding="utf-8").splitlines()]
    assert len(output) == 2
    assert [row["ticket_id"] for row in output] == [ticket_id, broken_id]
    assert all(row["visibility"] == "manual" for row in output)
    assert all(row["debug"]["fallback"] for row in output)
    for row in output:
        requested = " ".join(row["clarity"]["missing_information"]).casefold()
        assert all(term in requested for term in ("screen or task", "exact error message",
                                                   "record number", "steps to reproduce"))
    schema = json.loads((cli.Path(__file__).resolve().parents[1] / "data" / "schema" /
                         "prediction.schema.json").read_text(encoding="utf-8"))
    for row in output:
        validate(row, schema)


def test_view_unknown_ticket_prints_json_error(tmp_path, capsys):
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text("{}\n", encoding="utf-8")
    result = cli._run_view(str(predictions), "T-99999", "client")
    assert result != 0
    assert json.loads(capsys.readouterr().out) == {"error": "unknown_ticket_id", "ticket_id": "T-99999"}
