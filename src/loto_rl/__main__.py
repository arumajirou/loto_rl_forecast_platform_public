"""Local metadata CLI."""

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from .catalog import CatalogError, Deferred, collect, connect, records, summary
from .classify import classify


def main() -> int:
    p = argparse.ArgumentParser(prog="loto-rl")
    p.add_argument("--db", type=Path, required=True)
    sub = p.add_subparsers(dest="command", required=True)
    for command in ("collect", "status", "export", "classify"):
        c = sub.add_parser(command)
        c.add_argument("--snapshot", required=True)
        if command == "collect":
            c.add_argument("--max-pages", type=int, default=100)
            c.add_argument("--budget", type=float, default=300)
    a = p.parse_args()
    try:
        with closing(connect(a.db)) as db:
            if a.command == "collect":
                result = collect(db, a.snapshot, max_pages=a.max_pages, budget=a.budget)
            elif a.command == "status":
                result = summary(db, a.snapshot)
            else:
                for row in records(db, a.snapshot):
                    print(
                        json.dumps(
                            classify(row) if a.command == "classify" else row,
                            ensure_ascii=False,
                            sort_keys=True,
                        )
                    )
                return 0
            print(json.dumps(result, sort_keys=True))
            return 0 if result["complete"] else 75
    except Deferred as exc:
        print(f"DEFERRED: {exc}", file=sys.stderr)
        return 75
    except (CatalogError, OSError, sqlite3.Error):
        print(
            "FAILED: catalog or local storage error; inspect checkpoint",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
