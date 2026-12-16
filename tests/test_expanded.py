from contextlib import closing
from urllib.parse import parse_qs, urlsplit

import pytest

from loto_rl.catalog import (
    API,
    EXPANDED_FIELDS,
    EXPANDED_FIRST,
    FIRST,
    TAG,
    CatalogError,
    Page,
    collect,
    connect,
    records,
    summary,
)


def test_expanded_query():
    query = parse_qs(urlsplit(EXPANDED_FIRST).query)
    assert query["pipeline_tag"] == [TAG]
    assert query["expand"] == list(EXPANDED_FIELDS)
    assert "sha" in query["expand"]


def test_snapshot_modes_and_resume(tmp_path):
    revision = "a" * 40
    following = API + "?cursor=next"
    with closing(connect(tmp_path / "catalog.db")) as db:
        collect(db, "original", transport=lambda *_: Page(200, [{"id": "a/b"}]))
        with pytest.raises(CatalogError, match="SNAPSHOT_REQUEST_MISMATCH"):
            collect(db, "original", initial_url=EXPANDED_FIRST)

        def first(url, _timeout):
            assert url == EXPANDED_FIRST
            return Page(
                200,
                [{"id": "a/b", "sha": revision, "pipeline_tag": TAG}],
                f'<{following}>; rel="next"',
            )

        assert (
            collect(
                db, "expanded", initial_url=EXPANDED_FIRST, max_pages=1, transport=first
            )["complete"]
            == 0
        )
        with pytest.raises(CatalogError, match="SNAPSHOT_REQUEST_MISMATCH"):
            collect(db, "expanded", initial_url=FIRST)

        def last(url, _timeout):
            assert url == following
            return Page(200, [{"id": "a/c", "sha": revision, "pipeline_tag": TAG}])

        assert (
            collect(db, "expanded", initial_url=EXPANDED_FIRST, transport=last)[
                "complete"
            ]
            == 1
        )
        assert summary(db, "original")["missing_revision"] == 1
        assert [r["revision"] for r in records(db, "expanded")] == [revision, revision]


@pytest.mark.parametrize(
    ("payload", "error"),
    [
        ([{"id": "a/b", "pipeline_tag": TAG}], "EXPANDED_SHA_MISSING"),
        (
            [{"id": "a/b", "pipeline_tag": "text-generation", "sha": "a" * 40}],
            "EXPANDED_TASK_MISMATCH",
        ),
    ],
)
def test_expanded_rejects_invalid_page(tmp_path, payload, error):
    with closing(connect(tmp_path / "catalog.db")) as db:
        with pytest.raises(CatalogError, match=error):
            collect(
                db,
                "expanded",
                initial_url=EXPANDED_FIRST,
                transport=lambda *_: Page(200, payload),
            )
        assert summary(db, "expanded")["pages"] == 0
        assert not records(db, "expanded")
