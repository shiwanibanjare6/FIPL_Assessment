"""Assignment-defined metrics for a list of gold records and predictions."""

from __future__ import annotations

from typing import Any


def binary_f1(gold_positive: list[bool], predicted_positive: list[bool]) -> float:
    true_positive = sum(gold and predicted for gold, predicted in zip(gold_positive, predicted_positive))
    false_positive = sum(not gold and predicted for gold, predicted in zip(gold_positive, predicted_positive))
    false_negative = sum(gold and not predicted for gold, predicted in zip(gold_positive, predicted_positive))
    denominator = 2 * true_positive + false_positive + false_negative
    return 1.0 if denominator == 0 else 2 * true_positive / denominator


def calculate_metrics(gold_rows: list[dict[str, Any]], predictions: list[dict[str, Any]]) -> dict[str, float]:
    if len(gold_rows) != len(predictions):
        raise ValueError("Gold rows and predictions must have the same length.")
    count = len(gold_rows)
    gold_solvable = [bool(row["gold"]["solvable_by_ai"]) for row in gold_rows]
    predicted_solvable = [bool(row["solvable_by_ai"]["value"]) for row in predictions]
    gold_unclear = [not bool(row["gold"]["is_clear"]) for row in gold_rows]
    predicted_unclear = [not bool(row["clarity"]["is_clear"]) for row in predictions]
    gold_technical = [bool(row["gold"]["requires_technical_team"]) for row in gold_rows]
    predicted_technical = [bool(row["requires_technical_team"]) for row in predictions]
    solvability_accuracy = (sum(a == b for a, b in zip(gold_solvable, predicted_solvable)) / count
                            if count else 0.0)

    citation_rows = [(set(row["gold"].get("relevant_source_ids") or []),
                      {citation["id"] for citation in prediction.get("citations", [])})
                     for row, prediction in zip(gold_rows, predictions)
                     if row["gold"].get("relevant_source_ids")]
    citation_hit_rate = (sum(bool(expected & actual) for expected, actual in citation_rows) / len(citation_rows)
                         if citation_rows else 0.0)
    average_cost = (sum(float(row.get("telemetry", {}).get("cost_usd", 0.0)) for row in predictions) / count
                    if count else 0.0)
    return {
        "solvability_accuracy": round(solvability_accuracy, 4),
        "clarity_f1": round(binary_f1(gold_unclear, predicted_unclear), 4),
        "technical_routing_f1": round(binary_f1(gold_technical, predicted_technical), 4),
        "citation_hit_rate": round(citation_hit_rate, 4),
        "avg_cost_usd_per_ticket": round(average_cost, 4),
    }


def wrong_tickets(gold_rows: list[dict[str, Any]], predictions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    wrong = []
    for row, prediction in zip(gold_rows, predictions):
        gold = row["gold"]
        actual_citations = {citation["id"] for citation in prediction.get("citations", [])}
        expected_sources = set(gold.get("relevant_source_ids") or [])
        expected = {
            "solvable_by_ai": bool(gold["solvable_by_ai"]),
            "is_clear": bool(gold["is_clear"]),
            "module": gold["module"],
            "requires_technical_team": bool(gold["requires_technical_team"]),
        }
        actual = {
            "solvable_by_ai": bool(prediction["solvable_by_ai"]["value"]),
            "is_clear": bool(prediction["clarity"]["is_clear"]),
            "module": prediction["classification"]["module"],
            "requires_technical_team": bool(prediction["requires_technical_team"]),
        }
        mismatched = [field for field in expected if expected[field] != actual[field]]
        source_hit = bool(expected_sources & actual_citations)
        if expected_sources and not source_hit:
            mismatched.append("relevant_source_ids")
        if mismatched:
            wrong.append({"ticket_id": row["input"]["ticket_id"], "mismatched_fields": mismatched,
                          "expected": {**expected, "relevant_source_ids": sorted(expected_sources)},
                          "actual": {**actual, "citation_ids": sorted(actual_citations)}})
    return wrong
