"""Command line interface."""

import argparse
import json
from pathlib import Path
import re
import sys
import time

from .config import load_settings
from .llm import GroqLLM, UsageSnapshot
from .models import Prediction
from .pipeline import TicketPipeline, _fallback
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
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
