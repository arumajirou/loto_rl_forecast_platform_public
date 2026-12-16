import csv
import io
from datetime import date, timedelta

import pytest

from loto_rl.forecast import SPECS, bounds
from loto_rl.refresh import MINIMUM, ROBOTS, URLS, Client, FetchError, refresh


def make_csv(game, count, final_draw, change=False, age=1):
    out = io.StringIO(newline="")
    writer = csv.writer(out)
    prefix = "d" if game.startswith("numbers") else "n"
    positions = SPECS[game][0]
    writer.writerow(
        ["draw_no", "draw_date", *(f"{prefix}{i + 1}" for i in range(positions))]
    )
    for i in range(count):
        values = [bounds(game, p)[0] for p in range(positions)]
        if change and i == 0:
            values[-1] += 1
        writer.writerow(
            [
                final_draw - count + i + 1,
                (date.today() - timedelta(days=age + count - i - 1)).isoformat(),
                *values,
            ]
        )
    return out.getvalue().encode()


def inputs(root):
    root.mkdir()
    for game in SPECS:
        (root / f"{game}.csv").write_bytes(
            make_csv(game, 100, MINIMUM[game] - 1, age=2)
        )


def test_refresh_six_games(tmp_path):
    source = tmp_path / "source"
    inputs(source)
    before = {p.name: p.read_bytes() for p in source.iterdir()}

    def transport(url):
        if url == ROBOTS:
            return b"User-agent: *\nDisallow:\n"
        game = next(g for g, u in URLS.items() if u == url)
        return make_csv(game, 101, MINIMUM[game])

    report = refresh(source, tmp_path / "fresh", transport)
    assert report["status"] == "SOURCE_RECENT_UNCONFIRMED"
    assert report["official_crosscheck"] == "PENDING"
    assert all(r["added_rows"] == 1 for r in report["games"].values())
    assert len(list((tmp_path / "fresh" / "accepted").iterdir())) == 6
    assert before == {p.name: p.read_bytes() for p in source.iterdir()}


@pytest.mark.parametrize(
    "mode,reason",
    [
        ("conflict", "HISTORY_CONFLICT_OR_TRUNCATION"),
        ("old", "STALE_INPUT"),
        ("denied", "ROBOTS_DISALLOWED"),
        ("unavailable", "ROBOTS_UNVERIFIED"),
    ],
)
def test_fail_closed(tmp_path, mode, reason):
    source = tmp_path / "source"
    inputs(source)

    def transport(url):
        if url == ROBOTS:
            if mode == "unavailable":
                raise FetchError("NETWORK_ERROR")
            return (
                b"User-agent: *\nDisallow: /csv/\n"
                if mode == "denied"
                else b"User-agent: *\nDisallow:\n"
            )
        assert mode not in ("denied", "unavailable")
        game = next(g for g, u in URLS.items() if u == url)
        if mode == "old":
            return (source / f"{game}.csv").read_bytes()
        return make_csv(game, 101, MINIMUM[game], change=True)

    report = refresh(source, tmp_path / "fresh", transport)
    assert report["status"] == "PARTIAL_OR_BLOCKED"
    assert all(r["reason"] == reason for r in report["games"].values())
    assert not list((tmp_path / "fresh" / "accepted").iterdir())


def test_client_rejects_unapproved_url():
    with pytest.raises(FetchError, match="UNAPPROVED_URL"):
        Client()("https://example.org/")


def test_rate_limit_blocks_remaining_requests(monkeypatch):
    from urllib.error import HTTPError

    client = Client()
    calls = []

    def limited(request, timeout):
        calls.append(request.full_url)
        raise HTTPError(request.full_url, 429, "limited", {}, io.BytesIO())

    monkeypatch.setattr(client.opener, "open", limited)
    monkeypatch.setattr("loto_rl.refresh.time.sleep", lambda _: None)
    with pytest.raises(FetchError, match="RATE_LIMITED"):
        client(URLS["mini"])
    with pytest.raises(FetchError, match="RATE_LIMITED"):
        client(URLS["loto6"])
    assert calls == [URLS["mini"]]


def test_retry_budget(monkeypatch):
    from urllib.error import HTTPError

    client = Client()
    calls = []

    def failed(request, timeout):
        calls.append(request.full_url)
        raise HTTPError(request.full_url, 503, "failed", {}, io.BytesIO())

    monkeypatch.setattr(client.opener, "open", failed)
    monkeypatch.setattr("loto_rl.refresh.time.sleep", lambda _: None)
    with pytest.raises(FetchError, match="HTTP_503"):
        client(URLS["mini"])
    assert calls == [URLS["mini"]] * 3


@pytest.mark.parametrize(
    "crawl,rate,expected",
    [(3, "2/9", 4.5), (8, "2/9", 8.0), (0, "10/1", 2.0), (31, "2/9", None)],
)
def test_robots_interval(tmp_path, monkeypatch, crawl, rate, expected):
    source = tmp_path / "source"
    inputs(source)
    client = Client()
    intervals = []

    def transport(self, url):
        if url == ROBOTS:
            return f"User-agent: *\nDisallow:\nCrawl-delay: {crawl}\nRequest-rate: {rate}\n".encode()
        intervals.append(self.interval)
        game = next(g for g, u in URLS.items() if u == url)
        return make_csv(game, 101, MINIMUM[game])

    monkeypatch.setattr(Client, "__call__", transport)
    report = refresh(source, tmp_path / "fresh", client)
    if expected is None:
        assert report["status"] == "PARTIAL_OR_BLOCKED"
        assert not intervals
    else:
        assert report["status"] == "SOURCE_RECENT_UNCONFIRMED"
        assert intervals == [expected] * 6
