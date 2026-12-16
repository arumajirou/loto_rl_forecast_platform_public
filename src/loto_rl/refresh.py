"""Bounded read-only acquisition of the established six-game CSV source."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener
from urllib.robotparser import RobotFileParser
from zoneinfo import ZoneInfo

from loto_rl.forecast import SPECS, fingerprint, load

BASE = "https://loto-life.net"
AGENT = "loto-rl-research/1.0"
# Public dataset index observed on 2026-12-16 JST; lower bounds, not a live certification.
MINIMUM = {
    "mini": 1417,
    "loto6": 2163,
    "loto7": 707,
    "bingo5": 500,
    "numbers3": 7136,
    "numbers4": 7136,
}
MAX_BYTES = 8 * 1024 * 1024
URLS = {game: f"{BASE}/csv/{game}" for game in SPECS}
ROBOTS = f"{BASE}/robots.txt"


class FetchError(ValueError):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Client:
    def __init__(self) -> None:
        self.opener = build_opener(NoRedirect())
        self.interval = 2.0
        self.last = 0.0
        self.blocked = False

    def __call__(self, url: str) -> bytes:
        if url not in (ROBOTS, *URLS.values()):
            raise FetchError("UNAPPROVED_URL")
        if self.blocked:
            raise FetchError("RATE_LIMITED")
        for attempt in range(3):
            time.sleep(max(0.0, self.interval - (time.monotonic() - self.last)))
            self.last = time.monotonic()
            try:
                request = Request(
                    url,
                    headers={
                        "User-Agent": AGENT,
                        "Accept": "text/plain,text/csv,*/*;q=0.1",
                    },
                )
                with self.opener.open(request, timeout=20) as response:
                    if response.geturl() != url or response.status != 200:
                        raise FetchError("UNEXPECTED_RESPONSE")
                    data = response.read(MAX_BYTES + 1)
                    if not data or len(data) > MAX_BYTES:
                        raise FetchError("INVALID_SIZE")
                    return data
            except HTTPError as exc:
                status = exc.code
                exc.close()
                if status == 429:
                    self.blocked = True
                    raise FetchError("RATE_LIMITED") from None
                if status == 404 and url == ROBOTS:
                    return b"User-agent: *\nDisallow:\n"
                if status < 500 or attempt == 2:
                    raise FetchError(f"HTTP_{status}") from None
            except (URLError, TimeoutError, OSError):
                if attempt == 2:
                    raise FetchError("NETWORK_ERROR") from None
        raise FetchError("NETWORK_ERROR")


def refresh(
    source: Path, output: Path, fetch: Callable[[str], bytes]
) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=False)
    raw_dir = output / "raw"
    accepted = output / "accepted"
    raw_dir.mkdir()
    accepted.mkdir()
    now = datetime.now(ZoneInfo("Asia/Tokyo"))
    report: dict[str, Any] = {
        "observed_at": now.isoformat(),
        "source": BASE,
        "status": "PARTIAL_OR_BLOCKED",
        "official_crosscheck": "PENDING",
        "games": {},
    }
    robots = RobotFileParser()
    try:
        robots_text = fetch(ROBOTS).decode("utf-8-sig")
        if robots_text.lstrip().startswith("<"):
            raise FetchError("INVALID_ROBOTS")
        robots.parse(robots_text.splitlines())
        delay = float(robots.crawl_delay(AGENT) or 0)
        request_rate = robots.request_rate(AGENT)
        if request_rate:
            delay = max(
                delay, float(request_rate.seconds) / float(request_rate.requests)
            )
        if not 0 <= delay <= 30:
            raise FetchError("ROBOTS_DELAY_TOO_LONG")
        if isinstance(fetch, Client):
            fetch.interval = max(fetch.interval, delay)
    except (ValueError, OSError, ZeroDivisionError):
        report["games"] = {
            game: {"status": "BLOCKED", "reason": "ROBOTS_UNVERIFIED"} for game in SPECS
        }
    else:
        for game in SPECS:
            try:
                if not robots.can_fetch(AGENT, URLS[game]):
                    raise FetchError("ROBOTS_DISALLOWED")
                old = load(source / f"{game}.csv", game)
                old_hash = fingerprint(old)
                data = fetch(URLS[game])
                raw = raw_dir / f"{game}.csv"
                with raw.open("xb") as stream:
                    stream.write(data)
                rows = load(raw, game)
                current = {row[0]: row for row in rows}
                if len(rows) < len(old) or any(
                    current.get(row[0]) != row for row in old
                ):
                    raise FetchError("HISTORY_CONFLICT_OR_TRUNCATION")
                if fingerprint(load(source / f"{game}.csv", game)) != old_hash:
                    raise FetchError("SOURCE_CHANGED_DURING_RUN")
                age = (now.date() - rows[-1][1]).days
                if not 0 <= age <= 7 or rows[-1][0] < MINIMUM[game]:
                    raise FetchError("STALE_INPUT")
                with (accepted / f"{game}.csv").open("xb") as stream:
                    stream.write(data)
                report["games"][game] = {
                    "status": "SOURCE_RECENT_UNCONFIRMED",
                    "rows": len(rows),
                    "last_draw": rows[-1][0],
                    "last_date": rows[-1][1].isoformat(),
                    "added_rows": len(rows) - len(old),
                    "age_days": age,
                    "raw_sha256": hashlib.sha256(data).hexdigest(),
                    "history_sha256": fingerprint(rows),
                    "prior_history_sha256": old_hash,
                }
            except (ValueError, TypeError, OSError, csv.Error) as exc:
                code = (
                    str(exc)
                    if isinstance(exc, ValueError)
                    and str(exc).replace("_", "").isalnum()
                    and str(exc).isupper()
                    else type(exc).__name__
                )
                report["games"][game] = {"status": "BLOCKED", "reason": code}
            print(
                "REFRESH",
                game,
                report["games"][game]["status"],
                report["games"][game].get(
                    "reason", report["games"][game].get("last_draw")
                ),
                flush=True,
            )
    if all(
        item["status"] == "SOURCE_RECENT_UNCONFIRMED"
        for item in report["games"].values()
    ):
        report["status"] = "SOURCE_RECENT_UNCONFIRMED"
    with (output / "freshness.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = refresh(args.source, args.out, Client())
    print("REFRESH_STATUS=" + result["status"], flush=True)
    return 0 if result["status"] == "SOURCE_RECENT_UNCONFIRMED" else 2


if __name__ == "__main__":
    raise SystemExit(main())
