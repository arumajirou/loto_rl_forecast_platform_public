"""Resumable public Hub metadata ingestion; never loads model artifacts."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

API = "https://huggingface.co/api/models"
TAG = "reinforcement-learning"
FIRST = API + "?" + urlencode({"pipeline_tag": TAG, "limit": 100})
EXPANDED_FIELDS = (
    "sha",
    "pipeline_tag",
    "library_name",
    "tags",
    "downloads",
    "likes",
    "createdAt",
    "lastModified",
    "gated",
)
EXPANDED_FIRST = (
    API
    + "?"
    + urlencode(
        {"pipeline_tag": TAG, "limit": 100, "expand": EXPANDED_FIELDS}, doseq=True
    )
)
MAX_BYTES = 8 * 1024 * 1024


class CatalogError(Exception):
    """Sanitized failure; never contains a URL or response body."""


class Deferred(CatalogError):
    """Checkpoint preserved; resume later."""


@dataclass(frozen=True)
class Page:
    status: int
    payload: Any = None
    link: str = ""
    retry_after: str = ""


def validate_url(url: str) -> str:
    try:
        p = urlsplit(url)
        valid = (
            p.scheme == "https"
            and p.netloc == "huggingface.co"
            and p.path == "/api/models"
            and not p.fragment
            and not p.username
            and not p.password
            and parse_qs(p.query).get("pipeline_tag", [TAG]) == [TAG]
        )
    except ValueError:
        valid = False
    if not valid:
        raise CatalogError("URL_ALLOWLIST")
    return url


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def fetch(url: str, timeout: float) -> Page:
    validate_url(url)
    opener = build_opener(NoRedirect())
    try:
        with opener.open(
            Request(url, headers={"Accept": "application/json"}), timeout=timeout
        ) as r:
            body = r.read(MAX_BYTES + 1)
            if len(body) > MAX_BYTES:
                raise CatalogError("RESPONSE_TOO_LARGE")
            try:
                payload = json.loads(body)
            except (ValueError, UnicodeError):
                raise CatalogError("INVALID_JSON") from None
            return Page(r.status, payload, r.headers.get("Link", ""))
    except HTTPError as exc:
        try:
            return Page(exc.code, retry_after=exc.headers.get("Retry-After", ""))
        finally:
            exc.close()
    except (URLError, TimeoutError, OSError):
        raise CatalogError("TRANSIENT_NETWORK") from None


def next_url(current: str, link: str) -> str | None:
    matches = re.findall(
        r'<([^>]+)>\s*;\s*rel\s*=\s*"?next"?(?=\s*[,;]|\s*$)', link, re.IGNORECASE
    )
    if len(matches) > 1:
        raise CatalogError("MULTIPLE_NEXT_LINKS")
    if matches:
        return validate_url(urljoin(current, matches[0]))
    if re.search(r'\brel\s*=\s*"?next\b', link, re.IGNORECASE):
        raise CatalogError("MALFORMED_NEXT_LINK")
    return None


def canonical(obj: Any) -> str:
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def text_field(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def normalize(obj: Any) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise CatalogError("INVALID_MODEL")
    model_id = text_field(obj.get("id")) or text_field(obj.get("modelId"))
    if not model_id or not re.fullmatch(r"[\w.\-]+(?:/[\w.\-]+)?", model_id, re.ASCII):
        raise CatalogError("INVALID_MODEL_ID")
    revision = text_field(obj.get("sha"))
    if revision and not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        revision = None
    tags = obj.get("tags")
    tags = (
        sorted({x for x in tags if isinstance(x, str)})
        if isinstance(tags, list)
        else []
    )
    card = obj.get("cardData")
    license_ = text_field(card.get("license")) if isinstance(card, dict) else None
    licenses = sorted({t.split(":", 1)[1] for t in tags if t.startswith("license:")})
    if license_ is None and len(licenses) == 1:
        license_ = licenses[0]
    return {
        "model_id": model_id,
        "revision": revision.lower() if revision else None,
        "pipeline_tag": text_field(obj.get("pipeline_tag")),
        "library_name": text_field(obj.get("library_name")),
        "tags": tags,
        "license": license_,
        "license_tags": licenses,
        "downloads": obj.get("downloads")
        if type(obj.get("downloads")) is int
        else None,
        "likes": obj.get("likes") if type(obj.get("likes")) is int else None,
        "created_at": text_field(obj.get("createdAt")),
        "last_modified": text_field(obj.get("lastModified")),
        "gated": obj.get("gated")
        if isinstance(obj.get("gated"), (bool, str))
        else None,
    }


SCHEMA = """
CREATE TABLE IF NOT EXISTS snapshots (
    id TEXT PRIMARY KEY, next_url TEXT, pages INTEGER NOT NULL DEFAULT 0,
    complete INTEGER NOT NULL DEFAULT 0, not_before REAL NOT NULL DEFAULT 0,
    started REAL NOT NULL, finished REAL
);
CREATE TABLE IF NOT EXISTS snapshot_requests (
    snapshot TEXT PRIMARY KEY, initial_url TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS visited (
    snapshot TEXT NOT NULL, url_hash TEXT NOT NULL, PRIMARY KEY(snapshot, url_hash)
);
CREATE TABLE IF NOT EXISTS models (
    snapshot TEXT NOT NULL, model_id TEXT NOT NULL, revision TEXT NOT NULL,
    payload TEXT NOT NULL, metadata_hash TEXT NOT NULL, retrieved REAL NOT NULL,
    PRIMARY KEY(snapshot, model_id, revision)
);
CREATE TABLE IF NOT EXISTS errors (
    snapshot TEXT NOT NULL, at REAL NOT NULL, kind TEXT NOT NULL
);
"""


def connect(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(path, timeout=5)
    try:
        db.row_factory = sqlite3.Row
        db.executescript(SCHEMA)
    except BaseException:
        db.close()
        raise
    return db


def delay(value: str, now: float) -> float:
    try:
        return max(0.0, float(int(value)))
    except (ValueError, OverflowError):
        try:
            return max(0.0, parsedate_to_datetime(value).timestamp() - now)
        except (ValueError, TypeError, OverflowError):
            return 60.0


def collect(
    db: sqlite3.Connection,
    snapshot: str,
    *,
    initial_url: str = FIRST,
    max_pages: int = 100,
    budget: float = 300,
    request_timeout: float = 20,
    transport: Callable[[str, float], Page] = fetch,
    clock: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    if (
        not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", snapshot)
        or max_pages < 1
        or budget <= 0
        or request_timeout <= 0
    ):
        raise CatalogError("INVALID_ARGUMENT")
    if initial_url not in (FIRST, EXPANDED_FIRST):
        raise CatalogError("INVALID_INITIAL_URL")
    deadline = clock() + budget
    with db:
        created = db.execute(
            "INSERT OR IGNORE INTO snapshots(id,next_url,started) VALUES(?,?,?)",
            (snapshot, initial_url, clock()),
        ).rowcount
        # Legacy snapshots were created only with FIRST. Do not mix request modes.
        db.execute(
            "INSERT OR IGNORE INTO snapshot_requests VALUES(?,?)",
            (snapshot, initial_url if created else FIRST),
        )
        request = db.execute(
            "SELECT initial_url FROM snapshot_requests WHERE snapshot=?", (snapshot,)
        ).fetchone()
        if request[0] != initial_url:
            raise CatalogError("SNAPSHOT_REQUEST_MISMATCH")
    for _ in range(max_pages):
        row = db.execute("SELECT * FROM snapshots WHERE id=?", (snapshot,)).fetchone()
        if row["complete"]:
            break
        if row["not_before"] > clock() or clock() >= deadline:
            raise Deferred("RESUME_LATER")
        url = validate_url(row["next_url"])
        marker = digest(url)
        if db.execute(
            "SELECT 1 FROM visited WHERE snapshot=? AND url_hash=?", (snapshot, marker)
        ).fetchone():
            raise CatalogError("CURSOR_CYCLE")
        try:
            for attempt in range(3):
                remaining = deadline - clock()
                if remaining <= 0:
                    raise Deferred("TIME_BUDGET")
                try:
                    page = transport(url, min(request_timeout, remaining))
                except CatalogError as exc:
                    if str(exc) != "TRANSIENT_NETWORK" or attempt == 2:
                        raise
                else:
                    if page.status == 429:
                        with db:
                            db.execute(
                                "UPDATE snapshots SET not_before=? WHERE id=?",
                                (clock() + delay(page.retry_after, clock()), snapshot),
                            )
                        raise Deferred("RATE_LIMIT")
                    if 200 <= page.status < 300:
                        break
                    if not 500 <= page.status < 600 or attempt == 2:
                        raise CatalogError(f"HTTP_{page.status}")
                wait = float(2**attempt)
                if clock() + wait >= deadline:
                    raise Deferred("TIME_BUDGET")
                sleep(wait)
            else:
                raise CatalogError("RETRY_EXHAUSTED")
            if not isinstance(page.payload, list):
                raise CatalogError("INVALID_PAGE")
            models = [normalize(item) for item in page.payload]
            if initial_url == EXPANDED_FIRST:
                if any(model["pipeline_tag"] != TAG for model in models):
                    raise CatalogError("EXPANDED_TASK_MISMATCH")
                if models and not any(model["revision"] for model in models):
                    raise CatalogError("EXPANDED_SHA_MISSING")
            following = next_url(url, page.link)
            if following is not None and (
                digest(following) == marker
                or db.execute(
                    "SELECT 1 FROM visited WHERE snapshot=? AND url_hash=?",
                    (snapshot, digest(following)),
                ).fetchone()
            ):
                raise CatalogError("CURSOR_CYCLE")
            with db:
                # A stale worker cannot overwrite a later cursor.
                changed = db.execute(
                    "UPDATE snapshots SET next_url=?, pages=pages+1, complete=?, not_before=0, finished=? WHERE id=? AND next_url=?",
                    (
                        following,
                        int(following is None),
                        clock() if following is None else None,
                        snapshot,
                        url,
                    ),
                ).rowcount
                if changed != 1:
                    raise CatalogError("CONCURRENT_CURSOR_CHANGE")
                db.execute("INSERT INTO visited VALUES(?,?)", (snapshot, marker))
                for model in models:
                    payload = canonical(model)
                    db.execute(
                        "INSERT OR IGNORE INTO models VALUES(?,?,?,?,?,?)",
                        (
                            snapshot,
                            model["model_id"],
                            model["revision"] or "",
                            payload,
                            digest(payload),
                            clock(),
                        ),
                    )
        except CatalogError as exc:
            with db:
                db.execute(
                    "INSERT INTO errors VALUES(?,?,?)", (snapshot, clock(), str(exc))
                )
            raise
    return summary(db, snapshot)


def summary(db: sqlite3.Connection, snapshot: str) -> dict[str, Any]:
    state = db.execute(
        "SELECT pages,complete,started,finished,not_before FROM snapshots WHERE id=?",
        (snapshot,),
    ).fetchone()
    if state is None:
        raise CatalogError("UNKNOWN_SNAPSHOT")
    count = db.execute(
        "SELECT COUNT(*) AS records,COUNT(DISTINCT model_id) AS models,COALESCE(SUM(revision=''),0) AS missing_revision FROM models WHERE snapshot=?",
        (snapshot,),
    ).fetchone()
    return {"snapshot": snapshot, **dict(state), **dict(count)}


def records(db: sqlite3.Connection, snapshot: str) -> list[dict[str, Any]]:
    summary(db, snapshot)
    return [
        dict(
            json.loads(row["payload"]),
            metadata_hash=row["metadata_hash"],
            retrieved_at=datetime.fromtimestamp(row["retrieved"], UTC).isoformat(),
            snapshot_id=snapshot,
        )
        for row in db.execute(
            "SELECT payload,metadata_hash,retrieved FROM models WHERE snapshot=? ORDER BY model_id,revision",
            (snapshot,),
        )
    ]
