"""Metric formulas match validation/VALIDATION.md, including empty-positive F1."""

from solution.metrics import binary_f1, calculate_metrics, wrong_tickets


def test_f1_zero_positive_cases():
    assert binary_f1([False, False], [False, False]) == 1.0
    assert binary_f1([True, False], [False, False]) == 0.0


def test_metrics_use_all_tickets_and_only_gold_positive_citation_rows():
    gold = [
        {"input": {"ticket_id": "T-1"}, "gold": {"solvable_by_ai": True, "is_clear": False,
          "module": "sales", "requires_technical_team": False, "relevant_source_ids": ["T-100"]}},
        {"input": {"ticket_id": "T-2"}, "gold": {"solvable_by_ai": False, "is_clear": True,
          "module": "other", "requires_technical_team": True, "relevant_source_ids": []}},
    ]
    predictions = [
        {"solvable_by_ai": {"value": True}, "clarity": {"is_clear": False},
         "classification": {"module": "sales"}, "requires_technical_team": False,
         "citations": [{"id": "T-100"}], "telemetry": {"cost_usd": 0.0002}},
        {"solvable_by_ai": {"value": True}, "clarity": {"is_clear": False},
         "classification": {"module": "finance"}, "requires_technical_team": False,
         "citations": [], "telemetry": {"cost_usd": 0.0004}},
    ]
    assert calculate_metrics(gold, predictions) == {
        "solvability_accuracy": 0.5,
        "clarity_f1": 0.6667,
        "technical_routing_f1": 0.0,
        "citation_hit_rate": 1.0,
        "avg_cost_usd_per_ticket": 0.0003,
    }
    assert [row["ticket_id"] for row in wrong_tickets(gold, predictions)] == ["T-2"]
