"""Command line interface."""

import argparse
import sys

from .config import load_settings
from .search import build_index


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m solution")
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index", help="build the local search index")
    index.add_argument("--tickets", required=True)
    index.add_argument("--index-dir", default="index")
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
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
