"""Command line interface."""

import argparse
import json
from pathlib import Path
import re
import sys
import time

from .config import load_settings
from .evaluate import run_evaluation
from .llm import GroqLLM, UsageSnapshot
from .models import Prediction
from .pipeline import TicketPipeline, _fallback
from .privacy import PrivacyError, build_view, check_view_privacy
from .search import HybridSearch
from .search import build_index


class _UnavailableLLM:
    """Keeps predict's line contract when no provider key or SDK is available."""

    def __init__(self, settings):
        self.settings = settings

    def usage_snapshot(self):
        return UsageSnapshot(0, 0, 0.0)

    def reserve_ticket(self, estimated_tokens: int):
        return None

    def complete(self, **kwargs):
        raise RuntimeError("Provider unavailable")


def _prediction_json(prediction: Prediction) -> str:
    value = prediction.model_dump(mode="json")
    if value.get("debug") is None:
        value.pop("debug", None)
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _ticket_id_from_line(line: str) -> str:
    try:
        value = json.loads(line)
        if isinstance(value, dict) and isinstance(value.get("ticket_id"), str):
            return value["ticket_id"]
    except (json.JSONDecodeError, TypeError):
        pass
    match = re.search(r'"ticket_id"\s*:\s*"([^"\\]{1,100})"', line)
    return match.group(1) if match else "UNKNOWN"


def _run_predict(input_path: str, output_path: str, index_dir: str = "index") -> int:
    settings = load_settings()
    try:
        search = HybridSearch(index_dir, settings.embedding_model)
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1
    try:
        llm = GroqLLM(settings)
    except Exception:
        llm = _UnavailableLLM(settings)
    pipeline = TicketPipeline(search, llm)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with Path(input_path).open("r", encoding="utf-8") as source, out.open("w", encoding="utf-8", newline="\n") as target:
        for line in source:
            started = time.monotonic()
            try:
                row = json.loads(line)
                prediction = pipeline.process(row)
            except Exception:
                elapsed = (time.monotonic() - started) * 1000
                zero = llm.usage_snapshot()
                prediction = _fallback(_ticket_id_from_line(line), settings, elapsed, zero, zero,
                                       "bad_input_line")
            target.write(_prediction_json(prediction) + "\n")
            target.flush()
    return 0


def _run_view(predictions_path: str, ticket_id: str, role: str, user: str = "", assigned_to: str = "") -> int:
    try:
        prediction = None
        with Path(predictions_path).open("r", encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                if isinstance(row, dict) and row.get("ticket_id") == ticket_id:
                    prediction = row
                    break
        if prediction is None:
            print(json.dumps({"error": "unknown_ticket_id", "ticket_id": ticket_id}, ensure_ascii=False))
            return 1
        view = build_view(prediction, role=role, user=user, assigned_to=assigned_to)
        assigned_developer = role == "developer" and bool(user) and bool(assigned_to) and user == assigned_to
        if not assigned_developer:
            check_view_privacy(view)
        print(json.dumps(view, ensure_ascii=False, separators=(",", ":")))
        return 0
    except (OSError, json.JSONDecodeError):
        print(json.dumps({"error": "invalid_predictions_file"}))
        return 1
    except PrivacyError:
        print(json.dumps({"error": "view_blocked"}))
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m solution")
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index", help="build the local search index")
    index.add_argument("--tickets", required=True)
    index.add_argument("--index-dir", default="index")
    predict = commands.add_parser("predict", help="predict tickets from a JSONL input file")
    predict.add_argument("--input", required=True)
    predict.add_argument("--output", required=True)
    predict.add_argument("--index-dir", default="index")
    view = commands.add_parser("view", help="show a role-limited prediction")
    view.add_argument("--predictions", required=True)
    view.add_argument("--ticket-id", required=True)
    view.add_argument("--role", required=True, choices=("client", "support", "functional", "developer"))
    view.add_argument("--user", default="")
    view.add_argument("--assigned-to", default="")
    evaluate = commands.add_parser("evaluate", help="evaluate practice tickets and write metrics")
    evaluate.add_argument("--gold", required=True)
    evaluate.add_argument("--out", required=True)
    evaluate.add_argument("--index-dir", default="index")
    args = parser.parse_args()
    settings = load_settings()
    if args.command == "index":
        try:
            build_index(args.tickets, args.index_dir, settings.embedding_model)
        except Exception as exc:
            print(f"Index build failed: {exc}", file=sys.stderr)
            return 1
        print(f"Index built at {args.index_dir}")
        return 0
    if args.command == "predict":
        return _run_predict(args.input, args.output, args.index_dir)
    if args.command == "view":
        return _run_view(args.predictions, args.ticket_id, args.role, args.user, args.assigned_to)
    if args.command == "evaluate":
        return run_evaluation(args.gold, args.out, settings, args.index_dir)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
