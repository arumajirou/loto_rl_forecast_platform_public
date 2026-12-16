"""CPU-only, full-feedback contextual reward policy for next-draw research."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import date, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

SPECS = {
    "mini": (5, 31),
    "loto6": (6, 43),
    "loto7": (7, 37),
    "bingo5": (8, 40),
    "numbers3": (3, 9),
    "numbers4": (4, 9),
}
METHODS = ("contextual_reward", "empirical_hit", "midpoint", "persistence")
Draw = tuple[int, date, tuple[int, ...]]


def bounds(game: str, pos: int) -> tuple[int, int]:
    count, high = SPECS[game]
    if game.startswith("numbers"):
        return 0, 9
    if game == "bingo5":
        return 5 * pos + 1, 5 * pos + 5
    return pos + 1, high - count + pos + 1


def label(value: str) -> str:
    return "".join(unicodedata.normalize("NFKC", value).lower().split()).replace(
        "抽せん", "抽選"
    )


def field(headers: dict[str, str], aliases: tuple[str, ...]) -> str | None:
    matches = [headers[a] for a in aliases if a in headers]
    if len(matches) > 1:
        raise ValueError("AMBIGUOUS_COLUMN")
    return matches[0] if matches else None


def integer(value: str) -> int:
    text = unicodedata.normalize("NFKC", value).strip()
    if not re.fullmatch(r"[0-9]+(?:\.0+)?", text):
        raise ValueError("INVALID_INTEGER")
    return int(text.split(".")[0])


def parse_date(value: str) -> date:
    text = unicodedata.normalize("NFKC", value).strip()
    try:
        return datetime.fromisoformat(text).date()
    except ValueError:
        try:
            return datetime.strptime(text, "%Y/%m/%d").date()
        except ValueError:
            raise ValueError("INVALID_DATE") from None


def parse_digits(value: str, count: int) -> tuple[int, ...]:
    text = unicodedata.normalize("NFKC", value).strip()
    # Excel text literals are decoded as data, never evaluated as formulas.
    wrapped = re.fullmatch(r'="([0-9]+)"', text)
    if wrapped:
        text = wrapped.group(1)
    elif text.startswith("'"):
        text = text[1:]
    if re.fullmatch(r"[0-9]+(?:\.0+)?", text):
        text = text.split(".")[0]
        if len(text) <= count:
            return tuple(int(ch) for ch in text.zfill(count))
    elif re.fullmatch(r"[0-9](?:[ ,/-][0-9]){" + str(count - 1) + r"}", text):
        return tuple(int(ch) for ch in text if ch.isdigit())
    raise ValueError("INVALID_DIGITS")


def load(path: Path, game: str) -> list[Draw]:
    count, _ = SPECS[game]
    digits = game.startswith("numbers")
    rows: list[Draw] = []
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = raw.decode("cp932")
        except UnicodeDecodeError:
            raise ValueError("INVALID_ENCODING") from None
    reader = csv.DictReader(io.StringIO(text, newline=""))
    headers = {label(name): name for name in reader.fieldnames or []}
    if len(headers) != len(reader.fieldnames or []):
        raise ValueError("DUPLICATE_COLUMN")
    draw_col = field(headers, ("draw_no", "回号", "回別", "開催回", "回", "回数"))
    date_col = field(headers, ("draw_date", "抽選日", "開催日", "日付"))
    columns = []
    for i in range(1, count + 1):
        aliases = (
            (f"d{i}", f"digit{i}", f"数字{i}", f"桁{i}")
            if digits
            else (
                f"n{i}",
                f"num{i}",
                f"number{i}",
                f"本数字{i}",
                f"第{i}",
                f"第{i}数字",
                f"数字{i}",
                f"ボール{i}",
            )
        )
        columns.append(field(headers, aliases))
    combined = (
        field(
            headers,
            (
                "抽選数字",
                "抽選番号",
                "本数字",
                "当選番号",
                "当せん番号",
                "number",
                "digits",
            ),
        )
        if digits and not any(columns)
        else None
    )
    if (
        draw_col is None
        or date_col is None
        or (combined is None and any(c is None for c in columns))
    ):
        raise ValueError("INVALID_SCHEMA")
    for row in reader:
        if None in row or any(value is None for value in row.values()):
            raise ValueError("INVALID_ROW_WIDTH")
        if "game" in headers:
            declared_game = row[headers["game"]].strip()
            canonical_columns = {
                "draw_no",
                "draw_date",
                *(f"{'d' if digits else 'n'}{i}" for i in range(1, count + 1)),
            }
            blank_canonical = (
                not declared_game
                and path.name in {f"{game}.csv", f"canonical_{game}.csv"}
                and canonical_columns.issubset(headers)
            )
            if declared_game != game and not blank_canonical:
                raise ValueError("WRONG_GAME")
        draw_text = unicodedata.normalize("NFKC", row[draw_col]).strip()
        draw_text = draw_text.removeprefix("第").removesuffix("回").strip()
        number = integer(draw_text)
        when = parse_date(row[date_col])
        if combined is not None:
            values = parse_digits(row[combined], count)
        else:
            values = tuple(integer(row[c]) for c in columns if c is not None)
        if number < 1 or when > date.today():
            raise ValueError("INVALID_DRAW")
        for i, value in enumerate(values):
            lo, hi = bounds(game, i)
            if not lo <= value <= hi:
                raise ValueError("OUT_OF_RANGE")
        if game in ("mini", "loto6", "loto7") and any(
            a >= b for a, b in pairwise(values)
        ):
            raise ValueError("UNORDERED_DRAW")
        rows.append((number, when, values))
    if not rows:
        raise ValueError("EMPTY_INPUT")
    rows.sort()
    if any(b[0] != a[0] + 1 or b[1] <= a[1] for a, b in pairwise(rows)):
        raise ValueError("DRAW_GAP_DUPLICATE_OR_DATE_ORDER")
    return rows


def fingerprint(rows: list[Draw]) -> str:
    payload = [(n, d.isoformat(), v) for n, d, v in rows]
    return hashlib.sha256(
        json.dumps(payload, separators=(",", ":")).encode()
    ).hexdigest()


def discover(root: Path) -> dict[str, list[Path]]:
    found: dict[str, list[Path]] = {g: [] for g in SPECS}
    for directory, dirs, names in os.walk(root):
        depth = len(Path(directory).relative_to(root).parts)
        dirs[:] = sorted(
            d
            for d in dirs
            if not d.startswith(".")
            and d
            not in {
                "venv",
                "audit",
                "models",
                "node_modules",
                "docs",
                "features",
                "__pycache__",
            }
            and depth < 6
        )
        for game in SPECS:
            for name in sorted(set(names) & {f"{game}.csv", f"canonical_{game}.csv"}):
                path = Path(directory) / name
                if not path.is_symlink() and path.stat().st_size <= 64 * 1024 * 1024:
                    found[game].append(path)
    return found


def choose(paths: list[Path], game: str) -> list[Draw]:
    valid: dict[str, list[Draw]] = {}
    rejected: Counter[str] = Counter()
    for path in paths:
        try:
            rows = load(path, game)
        except (ValueError, TypeError, OSError, csv.Error) as exc:
            code = (
                str(exc)
                if isinstance(exc, ValueError) and re.fullmatch(r"[A-Z_]+", str(exc))
                else type(exc).__name__
            )
            rejected[code] += 1
            print("INPUT_REJECT", game, path, code, flush=True)
            continue
        valid[fingerprint(rows)] = rows
        print(
            "INPUT_ACCEPT",
            game,
            path,
            "rows",
            len(rows),
            "last_draw",
            rows[-1][0],
            flush=True,
        )
    if not valid:
        reason = ",".join(f"{code}={count}" for code, count in sorted(rejected.items()))
        raise ValueError("MISSING_VALID_INPUT" + (": " + reason if reason else ""))
    # Select a complete superset only; conflicting or disjoint histories fail closed.
    largest = max(valid.values(), key=len)
    by_draw = {row[0]: row for row in largest}
    if any(by_draw.get(row[0]) != row for rows in valid.values() for row in rows):
        raise ValueError("AMBIGUOUS_INPUT")
    return largest


class Policy:
    """Full feedback: every possible integer action has a known past reward."""

    def __init__(self, history: list[int], lo: int, hi: int) -> None:
        self.lo, self.hi = lo, hi
        self.global_counts = Counter(history)
        self.context: dict[int, Counter[int]] = defaultdict(Counter)
        for previous, actual in pairwise(history):
            self.context[self.bucket(previous)][actual] += 1
        self.mid = (lo + hi) / 2
        self.total = len(history)

    def bucket(self, value: int) -> int:
        return (value - self.lo) // 3

    @staticmethod
    def hits(counts: Counter[int], action: int) -> int:
        return sum(counts[a] for a in range(action - 1, action + 2))

    def predict(self, previous: int, method: str) -> int:
        if method == "persistence":
            return previous
        if method == "midpoint":
            return (self.lo + self.hi) // 2
        local = self.context.get(self.bucket(previous), Counter())
        return max(
            range(self.lo, self.hi + 1),
            key=lambda a: (
                self.hits(local, a) + 20 * self.hits(self.global_counts, a) / self.total
                if method == "contextual_reward"
                else self.hits(self.global_counts, a),
                -abs(a - self.mid),
                -a,
            ),
        )


def metrics(errors: list[int]) -> dict[str, float]:
    mse = sum(e * e for e in errors) / len(errors)
    return {
        "hit_at_1": sum(abs(e) <= 1 for e in errors) / len(errors),
        "mae": sum(abs(e) for e in errors) / len(errors),
        "mse": mse,
        "rmse": math.sqrt(mse),
    }


def evaluate(rows: list[Draw], game: str, holdout: int = 50) -> dict[str, Any]:
    if holdout < 1 or len(rows) < holdout + 50:
        raise ValueError("INSUFFICIENT_HISTORY")
    train, test = rows[:-holdout], rows[-holdout:]
    count, _ = SPECS[game]
    predictions: dict[str, list[int]] = {m: [] for m in METHODS}
    scores: dict[str, Any] = {}
    for method in METHODS:
        per_position = []
        by_draw: list[list[int]] = [[] for _ in test]
        for pos in range(count):
            lo, hi = bounds(game, pos)
            history = [r[2][pos] for r in train]
            policy = Policy(history, lo, hi)
            previous = history[-1]
            errors = []
            for i, row in enumerate(test):
                actual = row[2][pos]
                error = policy.predict(previous, method) - actual
                errors.append(error)
                by_draw[i].append(error)
                previous = actual
            per_position.append(metrics(errors))
            full = [r[2][pos] for r in rows]
            predictions[method].append(Policy(full, lo, hi).predict(full[-1], method))
        scores[method] = {
            **metrics([e for draw in by_draw for e in draw]),
            "all_positions_hit": sum(all(abs(e) <= 1 for e in draw) for draw in by_draw)
            / holdout,
            "positions": per_position,
        }
    next_values = predictions["contextual_reward"]
    legal_ticket = game not in ("mini", "loto6", "loto7") or all(
        a < b for a, b in pairwise(next_values)
    )
    result = {
        "game": game,
        "rows": len(rows),
        "train_rows": len(train),
        "holdout_rows": holdout,
        "as_of_draw": rows[-1][0],
        "as_of_date": rows[-1][1].isoformat(),
        "next_draw_no": rows[-1][0] + 1,
        "data_sha256": fingerprint(rows),
        "predictions": predictions,
        "metrics": scores,
        "primary_legal_ticket": legal_ticket,
    }
    result["prediction_sha256"] = hashlib.sha256(
        json.dumps(
            {
                "game": game,
                "as_of_draw": result["as_of_draw"],
                "data_sha256": result["data_sha256"],
                "predictions": predictions,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--holdout", type=int, default=50)
    args = parser.parse_args()
    if not args.data_root.is_dir() or args.holdout < 1:
        parser.error("invalid data root or holdout")
    args.out.mkdir(parents=True, exist_ok=True)
    candidates = discover(args.data_root)
    results: dict[str, Any] = {}
    for game in SPECS:
        try:
            result = evaluate(choose(candidates[game], game), game, args.holdout)
            results[game] = {"status": "PREDICTED", **result}
            print(
                game,
                result["next_draw_no"],
                result["predictions"]["contextual_reward"],
                flush=True,
            )
            age = (date.today() - date.fromisoformat(result["as_of_date"])).days
            print(
                "DATA_CUTOFF", game, result["as_of_date"], "age_days", age, flush=True
            )
            if age > 7:
                print("STALE_INPUT", game, "historical forecast only", flush=True)
        except ValueError as exc:
            results[game] = {"status": "BLOCKED", "reason": str(exc)}
            print(game, "BLOCKED", str(exc), flush=True)
            for path in candidates[game]:
                print("INPUT_CANDIDATE", path, flush=True)
    report = {
        "method": "full_feedback_contextual_reward_v1",
        "games": results,
        "warning": "Research position predictions, not guaranteed winnings or validated betting tickets.",
    }
    with (args.out / "predictions.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    with (args.out / "predictions.csv").open(
        "x", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(("game", "next_draw_no", "position", *METHODS))
        for game, result in results.items():
            if result["status"] == "PREDICTED":
                for pos in range(SPECS[game][0]):
                    writer.writerow(
                        (
                            game,
                            result["next_draw_no"],
                            pos + 1,
                            *(result["predictions"][m][pos] for m in METHODS),
                        )
                    )
    return 0 if all(r["status"] == "PREDICTED" for r in results.values()) else 2


if __name__ == "__main__":
    raise SystemExit(main())
