import sqlite3
from contextlib import ExitStack, closing
from pathlib import Path

import pytest

from loto_rl.catalog import (
    API,
    FIRST,
    CatalogError,
    Deferred,
    Page,
    collect,
    connect,
    records,
    summary,
    validate_url,
)
from loto_rl.classify import classify

NEXT = API + "?cursor=two"
LINK = f'<{NEXT}>; rel="next"'


@pytest.fixture
def db_factory():
    with ExitStack() as stack:

        def open_db(path):
            return stack.enter_context(closing(connect(path)))

        yield open_db


def model(name="org/model"):
    return {
        "id": name,
        "pipeline_tag": "reinforcement-learning",
        "tags": ["license:mit"],
    }


def test_resume_duplicate(tmp_path, db_factory):
    path = tmp_path / "db"
    db = db_factory(path)
    assert (
        collect(
            db,
            "s",
            max_pages=1,
            transport=lambda *_: Page(200, [model(), model()], LINK),
        )["complete"]
        == 0
    )
    db.close()
    db = db_factory(path)

    def last(url, timeout):
        assert url == NEXT
        return Page(200, [model(), model("org/other")])

    s = collect(db, "s", transport=last)
    assert (s["pages"], s["models"], s["missing_revision"], s["complete"]) == (
        2,
        2,
        2,
        1,
    )
    assert len(records(db, "s")) == 2
    assert (
        collect(
            db,
            "s",
            transport=lambda *_: pytest.fail("completed snapshot fetched again"),
        )
        == s
    )


@pytest.mark.parametrize("payload", [{}, [None], [{"id": "../../x"}]])
def test_bad_page(tmp_path, payload, db_factory):
    db = db_factory(tmp_path / "db")
    with pytest.raises(CatalogError):
        collect(db, "s", transport=lambda *_: Page(200, payload))
    assert summary(db, "s")["pages"] == 0
    assert summary(db, "s")["records"] == 0


def test_cycle(tmp_path, db_factory):
    db = db_factory(tmp_path / "db")
    with pytest.raises(CatalogError, match="CURSOR_CYCLE"):
        collect(
            db, "s", transport=lambda *_: Page(200, [model()], f'<{FIRST}>; rel="next"')
        )
    assert summary(db, "s")["pages"] == 0


@pytest.mark.parametrize(
    "url",
    [
        "http://huggingface.co/api/models",
        "https://evil.invalid/api/models",
        "https://huggingface.co/api/other",
        "https://huggingface.co@evil.invalid/api/models",
        API + "?pipeline_tag=text-generation",
    ],
)
def test_allowlist(url):
    with pytest.raises(CatalogError):
        validate_url(url)


def test_rate_limit(tmp_path, db_factory):
    db = db_factory(tmp_path / "db")
    with pytest.raises(Deferred, match="RATE_LIMIT"):
        collect(
            db,
            "s",
            transport=lambda *_: Page(429, retry_after="90"),
            clock=lambda: 1000,
        )
    with pytest.raises(Deferred, match="RESUME_LATER"):
        collect(
            db, "s", transport=lambda *_: pytest.fail("early retry"), clock=lambda: 1089
        )
    assert (
        collect(db, "s", transport=lambda *_: Page(200, [model()]), clock=lambda: 1091)[
            "complete"
        ]
        == 1
    )


def test_transient(tmp_path, db_factory):
    db = db_factory(tmp_path / "db")
    calls = iter([Page(503), Page(502), Page(200, [model()])])
    assert (
        collect(db, "s", transport=lambda *_: next(calls), sleep=lambda _: None)[
            "complete"
        ]
        == 1
    )


def test_retry_exhausted(tmp_path, db_factory):
    db = db_factory(tmp_path / "db")
    calls = []

    def fail(*_):
        calls.append(1)
        return Page(503)

    with pytest.raises(CatalogError, match="HTTP_503"):
        collect(db, "s", transport=fail, sleep=lambda _: None)
    assert len(calls) == 3
    assert summary(db, "s")["pages"] == 0


def test_rollback(tmp_path, db_factory):
    db = db_factory(tmp_path / "db")
    db.execute(
        "CREATE TRIGGER reject BEFORE INSERT ON models BEGIN SELECT RAISE(ABORT,'test'); END"
    )
    with pytest.raises(sqlite3.IntegrityError):
        collect(db, "s", transport=lambda *_: Page(200, [model()]))
    assert summary(db, "s")["pages"] == 0
    assert db.execute("SELECT COUNT(*) FROM visited").fetchone()[0] == 0
    db.execute("DROP TRIGGER reject")
    assert collect(db, "s", transport=lambda *_: Page(200, [model()]))["complete"] == 1


def test_classifier_never_certifies(tmp_path: Path, db_factory):
    db = db_factory(tmp_path / "db")
    collect(db, "s", transport=lambda *_: Page(200, [model()]))
    item = classify(records(db, "s")[0])
    assert item["category"] == "UNKNOWN"
    assert item["status"] == "DISCOVERED"
    assert not item["runtime_verified"]
    assert "revision" in item["missing"]
