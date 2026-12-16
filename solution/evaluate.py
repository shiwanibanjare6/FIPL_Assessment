"""Run the assignment practice set and write metrics plus per-ticket predictions."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

from .config import Settings
from .llm import GroqLLM
from .metrics import calculate_metrics, wrong_tickets
from .models import Prediction
from .pipeline import TicketPipeline
from .search import HybridSearch


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _json_prediction(prediction: Prediction) -> str:
    row = prediction.model_dump(mode="json")
    if row.get("debug") is None:
        row.pop("debug", None)
    return json.dumps(row, ensure_ascii=False, separators=(",", ":"))


def run_evaluation(gold_path: str, metrics_path: str, settings: Settings,
                   index_dir: str = "index") -> int:
    if settings.llm_cache:
        print("Set LLM_CACHE=0 before evaluation; cached responses are not allowed.", file=sys.stderr)
        return 1
    gold_file = Path(gold_path)
    metrics_file = Path(metrics_path)
    # Keep per-ticket evaluation records outside the submission folder.
    predictions_file = metrics_file.parent.parent / "predictions_eval.jsonl"
    try:
        gold_rows: list[dict[str, Any]] = json.loads(gold_file.read_text(encoding="utf-8"))
        search = HybridSearch(index_dir, settings.embedding_model)
        llm = GroqLLM(settings)
    except Exception as exc:
        print(f"Evaluation setup failed ({type(exc).__name__}); check the input, index, and Groq settings.",
              file=sys.stderr)
        return 1

    pipeline = TicketPipeline(search, llm)
    predictions: list[dict[str, Any]] = []
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        with predictions_file.open("w", encoding="utf-8", newline="\n") as target:
            for example in gold_rows:
                prediction = pipeline.process(example["input"])
                if (prediction.debug or {}).get("error_code") == "daily_limit":
                    print("Groq daily limit reached; evaluation stopped and metrics were not written.",
                          file=sys.stderr)
                    return 1
                row = prediction.model_dump(mode="json")
                if row.get("debug") is None:
                    row.pop("debug", None)
                predictions.append(row)
                target.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                target.flush()
    except KeyboardInterrupt:
        print("Evaluation interrupted; metrics were not written.", file=sys.stderr)
        return 1

    metrics = {
        "schema_version": "1.0",
        "candidate_name": settings.candidate_name,
        "dataset": gold_file.name,
        "n_tickets": len(gold_rows),
        "metrics": calculate_metrics(gold_rows, predictions),
    }
    temporary_metrics = metrics_file.with_name(metrics_file.name + ".tmp")
    temporary_metrics.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary_metrics.replace(metrics_file)

    latencies = [float(row.get("telemetry", {}).get("latency_ms", 0.0)) for row in predictions]
    fallback_count = sum(bool((row.get("debug") or {}).get("fallback")) for row in predictions)
    mistakes = wrong_tickets(gold_rows, predictions)
    print(f"Metrics written: {metrics_file}")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Latency p50: {_percentile(latencies, 0.50):.1f} ms")
    print(f"Latency p95: {_percentile(latencies, 0.95):.1f} ms")
    if fallback_count:
        print(f"WARNING: fallback predictions: {fallback_count}/{len(predictions)}", file=sys.stderr)
    else:
        print(f"Fallback predictions: 0/{len(predictions)}")
    if mistakes:
        print("Wrong tickets:")
        for mistake in mistakes:
            print(json.dumps(mistake, ensure_ascii=False, separators=(",", ":")))
    else:
        print("Wrong tickets: none")
    print(f"Predictions written: {predictions_file}")
    return 0
