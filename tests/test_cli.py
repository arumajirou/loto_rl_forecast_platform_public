import json
import sqlite3
import sys
from pathlib import Path

import pytest

from loto_rl import __main__ as cli
from loto_rl.catalog import API, Page, collect, connect


def invoke(monkeypatch, path: Path, command: str, *args: str) -> int:
    monkeypatch.setattr(
        sys, "argv", ["loto-rl", "--db", str(path), command, "--snapshot", "s", *args]
    )
    return cli.main()


def test_cli_roundtrip(tmp_path, monkeypatch, capsys):
    path = tmp_path / "catalog.sqlite"
    opened = []

    def track(p):
        db = connect(p)
        opened.append(db)
        return db

    def offline(db, snapshot, **kwargs):
        return collect(
            db,
            snapshot,
            transport=lambda *_: Page(200, [{"id": "org/model"}]),
            **kwargs,
        )

    monkeypatch.setattr(cli, "connect", track)
    monkeypatch.setattr(cli, "collect", offline)
    assert invoke(monkeypatch, path, "collect") == 0
    assert json.loads(capsys.readouterr().out)["models"] == 1
    assert invoke(monkeypatch, path, "status") == 0
    assert json.loads(capsys.readouterr().out)["complete"] == 1
    assert invoke(monkeypatch, path, "export") == 0
    assert json.loads(capsys.readouterr().out)["model_id"] == "org/model"
    assert invoke(monkeypatch, path, "classify") == 0
    assert json.loads(capsys.readouterr().out)["runtime_verified"] is False
    assert len(opened) == 4
    for db in opened:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            db.execute("SELECT 1")


def test_cli_partial_and_deferred(tmp_path, monkeypatch, capsys):
    path = tmp_path / "catalog.sqlite"

    def partial(db, snapshot, **kwargs):
        return collect(
            db,
            snapshot,
            transport=lambda *_: Page(200, [], f'<{API}?cursor=two>; rel="next"'),
            **kwargs,
        )

    monkeypatch.setattr(cli, "collect", partial)
    assert invoke(monkeypatch, path, "collect", "--max-pages", "1") == 75
    assert json.loads(capsys.readouterr().out)["complete"] == 0
    assert invoke(monkeypatch, path, "status") == 75
    assert json.loads(capsys.readouterr().out)["pages"] == 1

    def limited(db, snapshot, **kwargs):
        return collect(
            db,
            snapshot,
            transport=lambda *_: Page(429, retry_after="90"),
            **kwargs,
        )

    monkeypatch.setattr(cli, "collect", limited)
    assert invoke(monkeypatch, path, "collect") == 75
    assert "DEFERRED: RATE_LIMIT" in capsys.readouterr().err


def test_cli_unknown_snapshot(tmp_path, monkeypatch, capsys):
    assert invoke(monkeypatch, tmp_path / "catalog.sqlite", "status") == 1
    assert "FAILED:" in capsys.readouterr().err


def test_cli_invalid_database(tmp_path, monkeypatch, capsys):
    path = tmp_path / "catalog.sqlite"
    path.write_bytes(b"not a sqlite database")
    assert invoke(monkeypatch, path, "status") == 1
    assert "FAILED:" in capsys.readouterr().err


def test_connect_closes_after_schema_failure(tmp_path, monkeypatch):
    path = tmp_path / "catalog.sqlite"
    path.write_bytes(b"not a sqlite database")
    connection = sqlite3.connect(path)
    monkeypatch.setattr(sqlite3, "connect", lambda *_args, **_kwargs: connection)
    with pytest.raises(sqlite3.DatabaseError):
        connect(path)
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        connection.execute("SELECT 1")
