from datetime import date, timedelta

import pytest

from loto_rl.forecast import METHODS, SPECS, Policy, bounds, evaluate, load, metrics


def rows_for(game):
    count, _ = SPECS[game]
    return [
        (
            i + 1,
            date(2020, 1, 1) + timedelta(days=i),
            tuple(bounds(game, p)[0] + i % 3 for p in range(count)),
        )
        for i in range(110)
    ]


@pytest.mark.parametrize("game", SPECS)
def test_all_games(game):
    result = evaluate(rows_for(game), game)
    assert result["next_draw_no"] == 111
    assert result["train_rows"] == 60
    assert len(result["prediction_sha256"]) == 64
    for method in METHODS:
        assert len(result["predictions"][method]) == SPECS[game][0]
        for pos, value in enumerate(result["predictions"][method]):
            lo, hi = bounds(game, pos)
            assert lo <= value <= hi
        assert 0 <= result["metrics"][method]["hit_at_1"] <= 1
    assert result == evaluate(rows_for(game), game)


def test_reward_and_metrics():
    policy = Policy([0, 1, 2] * 30, 0, 9)
    assert policy.predict(0, "empirical_hit") == 1
    assert metrics([0, 1, -2])["hit_at_1"] == 2 / 3
    assert policy.predict(8, "persistence") == 8


def test_loader(tmp_path):
    path = tmp_path / "numbers3.csv"
    path.write_text(
        "draw_no,draw_date,d1,d2,d3\n2,2020-01-02,1,2,3\n1,2020-01-01,0,1,2\n"
    )
    assert load(path, "numbers3")[0][2] == (0, 1, 2)
    path.write_text("draw_no,draw_date,d1,d2,d3\n1,2020-01-01,0,1,10\n")
    with pytest.raises(ValueError, match="OUT_OF_RANGE"):
        load(path, "numbers3")


def test_short_history():
    with pytest.raises(ValueError, match="INSUFFICIENT_HISTORY"):
        evaluate(rows_for("loto7")[:90], "loto7")


def test_discovery_and_cli(tmp_path, monkeypatch):
    import csv
    import json
    import sys

    from loto_rl.forecast import main

    data = tmp_path / "data"
    data.mkdir()
    with (data / "numbers3.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("draw_no", "draw_date", "d1", "d2", "d3"))
        writer.writerows((n, d.isoformat(), *v) for n, d, v in rows_for("numbers3"))
    out = tmp_path / "out"
    monkeypatch.setattr(
        sys, "argv", ["forecast", "--data-root", str(data), "--out", str(out)]
    )
    assert main() == 2
    result = json.loads((out / "predictions.json").read_text())["games"]
    assert result["numbers3"]["status"] == "PREDICTED"
    assert result["loto7"]["status"] == "BLOCKED"
    assert len((out / "predictions.csv").read_text().splitlines()) == 4


@pytest.mark.parametrize("game", SPECS)
def test_cp932_raw_input(tmp_path, game):
    import csv

    count, _ = SPECS[game]
    digits = game.startswith("numbers")
    path = tmp_path / f"{game}.csv"
    history = rows_for(game)
    with path.open("w", encoding="cp932", newline="") as stream:
        writer = csv.writer(stream)
        columns = ["抽選数字"] if digits else [f"本数字{i + 1}" for i in range(count)]
        writer.writerow(["回号", "抽せん日", *columns])
        for n, d, values in history:
            fields = (
                ["".join(map(str, values)).lstrip("0") or "0"]
                if digits
                else list(values)
            )
            writer.writerow([f"第{n}回", d.strftime("%Y/%m/%d"), *fields])
    assert load(path, game) == history
    assert evaluate(load(path, game), game)["next_draw_no"] == 111


def test_compatible_and_conflicting_history(tmp_path):
    from loto_rl.forecast import choose

    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    header = "draw_no,draw_date,d1,d2,d3\n"
    a.write_text(header + "1,2020-01-01,0,1,2\n")
    b.write_text(header + "1,2020-01-01,0,1,2\n2,2020-01-02,1,2,3\n")
    assert len(choose([a, b], "numbers3")) == 2
    a.write_text(header + "1,2020-01-01,9,1,2\n")
    with pytest.raises(ValueError, match="AMBIGUOUS_INPUT"):
        choose([a, b], "numbers3")


def test_rejection_reason_is_sanitized(tmp_path, capsys):
    from loto_rl.forecast import choose

    p = tmp_path / "invalid.csv"
    p.write_text("draw_no,draw_date,d1,d2,d3\n1,2020-01-01,secret_text,0,1\n")
    with pytest.raises(ValueError, match="MISSING_VALID_INPUT: INVALID_INTEGER=1"):
        choose([p], "numbers3")
    assert "INVALID_INTEGER" in capsys.readouterr().out


def test_gap_remains_blocked(tmp_path):
    p = tmp_path / "gap.csv"
    p.write_text("draw_no,draw_date,d1,d2,d3\n1,2020-01-01,0,1,2\n3,2020-01-03,0,1,2\n")
    with pytest.raises(ValueError, match="DRAW_GAP_DUPLICATE_OR_DATE_ORDER"):
        load(p, "numbers3")


@pytest.mark.parametrize("game", ("numbers3", "numbers4"))
def test_blank_game_canonical_input(tmp_path, game):
    import csv

    count, _ = SPECS[game]
    path = tmp_path / f"{game}.csv"
    history = rows_for(game)
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["game", "draw_no", "draw_date", *(f"d{i + 1}" for i in range(count))]
        )
        writer.writerows(("", n, d.isoformat(), *v) for n, d, v in history)
    assert load(path, game) == history
    wrong_name = tmp_path / "unknown.csv"
    wrong_name.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="WRONG_GAME"):
        load(wrong_name, game)
    path.write_text(path.read_text().replace(",1,2020-01-01", "loto7,1,2020-01-01", 1))
    with pytest.raises(ValueError, match="WRONG_GAME"):
        load(path, game)


@pytest.mark.parametrize(
    "value,count,expected",
    [
        ('="012"', 3, (0, 1, 2)),
        ("'0123", 4, (0, 1, 2, 3)),
        ("0-1-2", 3, (0, 1, 2)),
        ("0 1 2 3", 4, (0, 1, 2, 3)),
        ("００１", 3, (0, 0, 1)),
    ],
)
def test_digit_text_literals(value, count, expected):
    from loto_rl.forecast import parse_digits

    assert parse_digits(value, count) == expected


@pytest.mark.parametrize("value", ["=1+2", '="123"+1', "1234", "1-23", "abc123", ""])
def test_unsafe_or_invalid_digit_literal(value):
    from loto_rl.forecast import parse_digits

    with pytest.raises(ValueError, match="INVALID_DIGITS"):
        parse_digits(value, 3)
