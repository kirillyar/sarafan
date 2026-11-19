"""Publishing part of the documents, and stopping when embedding fails. Values are invented."""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from sarafan.documents import Document
from sarafan.opennotebook import OpenNotebookClient
from sarafan.publish import MANIFEST_FILE, FilePublisher, PublishReport, Selection
from sarafan.storage import Store
from tests.opennotebook_fake import URL, FakeOpenNotebook, serve
from tests.test_publish import CHAT_ID, _doc, _publisher


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Store]:
    with Store.open(tmp_path / "state.sqlite", CHAT_ID) as s:
        yield s


def _docs(version: str) -> list[Document]:
    """Three documents of clearly different sizes: Tyres < Engine < Electrics."""
    return [
        _doc("Engine", f"5W-30 {version} " * 3),
        _doc("Tyres", version),
        _doc("Electrics", f"fuse {version} " * 9),
    ]


def _published(fake: FakeOpenNotebook, store: Store) -> dict[str, tuple[str, str]]:
    """Document key -> (source id, uploaded text) of every recorded source."""
    return {
        s.document_key: (s.source_id, fake.sources[s.source_id].content)
        for s in store.load_sources()
    }


def _first_run(client: OpenNotebookClient, store: Store) -> None:
    report = _publisher(client, store).publish([*_docs("v1"), _doc("Old topic")])
    assert len(report.created) == 4


def test_only_leaves_every_other_document_and_source_as_it_is(store: Store) -> None:
    fake = FakeOpenNotebook()
    with serve(fake), OpenNotebookClient(URL) as client:
        _first_run(client, store)
        before = _published(fake, store)
        report = _publisher(client, store).publish(_docs("v2"), Selection(only="ENGINE"))
        assert report.replaced == ["Example Club — Engine"]
        assert (report.created, report.unchanged, report.left) == ([], [], [])
        assert report.outside == 2
        assert (report.removed, report.held) == (0, ["Old topic"])  # does not match --only
        after = _published(fake, store)
        assert after["Engine"] != before["Engine"]
        for key in ("Tyres", "Electrics", "Old topic"):
            assert after[key] == before[key]
        assert fake.deleted == [before["Engine"][0]]

        # Selecting the vanished document removes it, and only it.
        report = _publisher(client, store).publish(_docs("v2"), Selection(only="old topic"))
        assert (report.removed_documents, report.outside) == (["Old topic"], 3)
        assert set(_published(fake, store)) == {"Engine", "Tyres", "Electrics"}


def test_limit_publishes_the_smallest_first_and_a_later_run_continues(store: Store) -> None:
    fake = FakeOpenNotebook()
    with serve(fake), OpenNotebookClient(URL) as client:
        _first_run(client, store)
        before = _published(fake, store)
        report = _publisher(client, store).publish(_docs("v2"), Selection(limit=1))
        assert report.replaced == ["Example Club — Tyres"]
        assert report.left == ["Example Club — Engine", "Example Club — Electrics"]
        assert (report.removed, report.held) == (0, ["Old topic"])  # not before the rest is up
        after = _published(fake, store)
        for key in ("Engine", "Electrics", "Old topic"):
            assert after[key] == before[key]

        report = _publisher(client, store).publish(_docs("v2"), Selection(limit=1))
        assert (report.replaced, report.unchanged) == (
            ["Example Club — Engine"],
            ["Example Club — Tyres"],
        )
        assert report.left == ["Example Club — Electrics"]

        report = _publisher(client, store).publish(_docs("v2"))
        assert report.replaced == ["Example Club — Electrics"]
        assert (report.left, report.held, report.removed_documents) == ([], [], ["Old topic"])
        assert set(_published(fake, store)) == {"Engine", "Tyres", "Electrics"}


def _break_second_embedding(fake: FakeOpenNotebook, client: OpenNotebookClient, how: str) -> None:
    real = client.embed_source
    calls: list[str] = []

    def embed(source_id: str) -> str:
        calls.append(source_id)
        if len(calls) == 2:
            if how == "fail":
                fake.job_success = False
            else:
                fake.job_statuses = ["running"]
        return real(source_id)

    client.embed_source = embed  # type: ignore[method-assign]


def _check_stopped(report: PublishReport, reason: str) -> None:
    assert reason in report.stopped
    assert report.replaced == ["Example Club — Tyres"]  # done before the stop, kept
    assert report.left == ["Example Club — Engine", "Example Club — Electrics"]
    assert (report.removed, report.held) == (0, ["Old topic"])


def test_a_failed_embedding_stops_the_run_and_keeps_what_is_done(store: Store) -> None:
    fake = FakeOpenNotebook()
    with serve(fake), OpenNotebookClient(URL) as client:
        _first_run(client, store)
        before = _published(fake, store)
        _break_second_embedding(fake, client, "fail")
        report = _publisher(client, store).publish(_docs("v2"))
        _check_stopped(report, "embedding 'Example Club — Engine' failed")
        after = _published(fake, store)
        assert after["Engine"] == before["Engine"]  # the old source stays live
        assert len(fake.sources) == 4  # the failed new one is deleted again
        assert {s.state for s in store.load_sources()} == {"live"}

        fake.job_success = True
        report = _publisher(client, store).publish(_docs("v2"))
        assert report.replaced == ["Example Club — Engine", "Example Club — Electrics"]
        assert report.removed_documents == ["Old topic"]


def test_a_stalled_embedding_stops_the_run_and_leaves_its_source_pending(store: Store) -> None:
    fake = FakeOpenNotebook()
    with serve(fake), OpenNotebookClient(URL) as client:
        _first_run(client, store)
        _break_second_embedding(fake, client, "stall")
        report = _publisher(client, store, timeout=5).publish(_docs("v2"))
        _check_stopped(report, "gave up waiting for the embedding of 'Example Club — Engine'")
        [pending] = [s for s in store.load_sources() if s.state == "pending"]
        assert pending.source_id in fake.sources

        fake.job_statuses = ["completed"]
        fake.jobs[pending.embed_command].statuses = ["completed"]
        report = _publisher(client, store).publish(_docs("v2"))
        assert report.replaced == ["Example Club — Engine", "Example Club — Electrics"]
        assert report.removed == 2  # the pending leftover and the vanished document
        assert pending.source_id in fake.deleted


# Files


def test_file_publisher_selection_leaves_other_files_and_manifest_entries(tmp_path: Path) -> None:
    out = tmp_path / "docs"
    publisher = FilePublisher(out, CHAT_ID)
    publisher.publish([*_docs("v1"), _doc("Old topic")])
    manifest_path = out / MANIFEST_FILE.format(chat_id=CHAT_ID)
    before = {p.name: p.read_text("utf-8") for p in out.glob("*.md")}

    report = publisher.publish(_docs("v2"), Selection(only="engine"))
    assert (report.replaced, report.outside, report.held) == (
        ["Example Club — Engine"],
        2,
        ["Example Club — Old topic"],
    )
    after = {p.name: p.read_text("utf-8") for p in out.glob("*.md")}
    changed = {name for name in before if before[name] != after.get(name)}
    assert changed == {"Example Club — Engine.md"}
    manifest = json.loads(manifest_path.read_text("utf-8"))
    assert manifest["Example Club — Tyres.md"] == "hash of Tyres v1"  # still the file on disk
    assert manifest["Example Club — Engine.md"] == "hash of Engine " + "5W-30 v2 " * 3

    report = publisher.publish(_docs("v2"), Selection(limit=1))
    assert (report.replaced, report.left) == (
        ["Example Club — Tyres"],
        ["Example Club — Electrics"],
    )
    assert (out / "Example Club — Old topic.md").exists()

    report = publisher.publish(_docs("v2"))
    assert report.replaced == ["Example Club — Electrics"]
    assert report.removed_documents == ["Example Club — Old topic"]
    assert not (out / "Example Club — Old topic.md").exists()
    assert set(json.loads(manifest_path.read_text("utf-8"))) == {
        "Example Club — Engine.md",
        "Example Club — Tyres.md",
        "Example Club — Electrics.md",
    }


def test_a_foreign_file_outside_the_selection_does_not_stop_it(tmp_path: Path) -> None:
    out = tmp_path / "docs"
    out.mkdir()
    (out / "Example Club — Tyres.md").write_text("the owner's own file", "utf-8")
    report = FilePublisher(out, CHAT_ID).publish(_docs("v1"), Selection(only="engine"))
    assert report.created == ["Example Club — Engine"]
    assert (out / "Example Club — Tyres.md").read_text("utf-8") == "the owner's own file"
