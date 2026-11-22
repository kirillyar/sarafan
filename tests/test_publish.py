"""Publishing documents to files and to a fake open-notebook. All values are invented."""

import dataclasses
import datetime as dt
import json
import re
import shlex
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from sarafan.cards import PROMPT_KEY
from sarafan.cli import app
from sarafan.config import load_config
from sarafan.documents import Document, Documents, build_documents
from sarafan.errors import SarafanError
from sarafan.evals import CACHE_FILE, run_public_eval
from sarafan.models import Pseudonym, PublishedSource
from sarafan.opennotebook import Job, OpenNotebookClient
from sarafan.publish import (
    MANIFEST_FILE,
    FilePublisher,
    OpenNotebookPublisher,
    Selection,
    Waiter,
    run_notebook_check,
)
from sarafan.storage import Store
from sarafan.tokens import chunk_counter
from tests.opennotebook_fake import URL, FakeJob, FakeOpenNotebook, serve

CHAT_ID = 1234
NOTEBOOK = "Cars"
MANIFEST = MANIFEST_FILE.format(chat_id=CHAT_ID)


def _doc(key: str, text: str = "5W-30") -> Document:
    title = f"Example Club — {key}"
    upload = f"## Which oil?\n{text}\n\n## Which tyres?\nAny.\n"
    return Document(
        key=key,
        title_prefix="Example Club — ",
        topic=key,
        content=f"# {title}\n\n{upload}",
        upload=upload,
        content_hash=f"hash of {key} {text}",
        cards=2,
    )


# Files


def test_file_publisher(tmp_path: Path) -> None:
    out = tmp_path / "docs"
    publisher = FilePublisher(out, CHAT_ID)
    first = publisher.publish([_doc("Engine"), _doc("Tyres / wheels")])
    assert first.created == ["Example Club — Engine", "Example Club — Tyres / wheels"]
    engine = out / "Example Club — Engine.md"
    assert engine.read_text("utf-8") == _doc("Engine").content
    assert (out / "Example Club — Tyres _ wheels.md").exists()
    (out / "notes.md").write_text("the owner's own file", "utf-8")

    again = publisher.publish([_doc("Engine"), _doc("Tyres / wheels")])
    assert (again.created, again.replaced, again.removed) == ([], [], 0)
    assert len(again.unchanged) == 2

    changed = publisher.publish([_doc("Engine", "0W-30")])
    assert changed.replaced == ["Example Club — Engine"]
    assert changed.removed == 1
    assert changed.removed_documents == ["Example Club — Tyres _ wheels"]
    assert "0W-30" in engine.read_text("utf-8")
    assert not (out / "Example Club — Tyres _ wheels.md").exists()
    assert (out / "notes.md").exists()  # not in the manifest, never touched
    manifest = json.loads((out / MANIFEST).read_text("utf-8"))
    assert manifest == {"Example Club — Engine.md": "hash of Engine 0W-30"}


def test_file_publisher_recovers_after_installing_its_first_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    documents = [_doc("Engine"), _doc("Tyres")]
    publisher = FilePublisher(tmp_path, CHAT_ID)
    link = Path.hardlink_to

    def interrupt_after_link(path: Path, target: Path) -> None:
        link(path, target)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(Path, "hardlink_to", interrupt_after_link)
        with pytest.raises(KeyboardInterrupt):
            publisher.publish(documents)

    assert {path.name for path in tmp_path.glob("*.md")} == {"Example Club — Engine.md"}
    report = FilePublisher(tmp_path, CHAT_ID).publish(documents)
    assert report.unchanged == [documents[0].title]
    assert report.created == [documents[1].title]
    names = {f"{doc.title}.md": doc.content_hash for doc in documents}
    assert json.loads((tmp_path / MANIFEST).read_text("utf-8")) == names
    expected = {*names, MANIFEST}
    if sys.platform == "win32":
        expected.add(".sarafan-publish.lock")
    assert {path.name for path in tmp_path.iterdir()} == expected


@pytest.mark.parametrize("before", [True, False])
def test_file_publisher_recovers_replacement_and_uses_current_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, before: bool
) -> None:
    publisher = FilePublisher(tmp_path, CHAT_ID)
    engine = tmp_path / "Example Club — Engine.md"
    old_engine = _doc("Engine")
    changed_engine = _doc("Engine", "changed")
    old_tyres, new_tyres = _doc("Tyres"), _doc("Tyres", "new")
    publisher.publish([old_engine, old_tyres])
    replace = Path.replace

    def interrupt_replacement(path: Path, target: Path) -> Path:
        if target != engine:
            return replace(path, target)
        if not before:
            replace(path, target)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt_replacement)
        with pytest.raises(KeyboardInterrupt):
            publisher.publish([changed_engine, old_tyres])

    installed = old_engine if before else changed_engine
    assert engine.read_text("utf-8") == installed.content
    report = publisher.publish([old_engine, new_tyres], Selection(only="tyres"))
    assert report.replaced == [new_tyres.title]
    assert report.outside_changed == (0 if before else 1)
    assert engine.read_text("utf-8") == installed.content
    assert json.loads(publisher.manifest_path.read_text("utf-8"))[engine.name] == (
        installed.content_hash
    )
    publisher.publish([old_engine, new_tyres])
    assert engine.read_text("utf-8") == old_engine.content


@pytest.mark.parametrize("before", [True, False])
def test_file_publisher_recovers_interrupted_manifest_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, before: bool
) -> None:
    publisher = FilePublisher(tmp_path, CHAT_ID)
    old, new = _doc("Engine"), _doc("Engine", "new")
    publisher.publish([old])
    replace = Path.replace

    def interrupt_manifest(path: Path, target: Path) -> Path:
        if target != publisher.manifest_path:
            return replace(path, target)
        if not before:
            replace(path, target)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt_manifest)
        with pytest.raises(KeyboardInterrupt):
            publisher.publish([new])

    name = f"{new.title}.md"
    assert json.loads(publisher.manifest_path.read_text("utf-8")) == {
        name: old.content_hash if before else new.content_hash
    }
    assert publisher.publish([new]).unchanged == [new.title]
    assert (tmp_path / name).read_text("utf-8") == new.content
    assert json.loads(publisher.manifest_path.read_text("utf-8")) == {name: new.content_hash}
    assert list(tmp_path.glob("*.work")) == []


def test_file_publisher_releases_name_removed_before_interruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    publisher = FilePublisher(tmp_path, CHAT_ID)
    old, new = _doc("Old"), _doc("New")
    publisher.publish([old])
    old_path = tmp_path / f"{old.title}.md"
    replace = Path.replace

    def interrupt_removal(path: Path, target: Path) -> Path:
        result = replace(path, target)
        if path == old_path:
            raise KeyboardInterrupt
        return result

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt_removal)
        with pytest.raises(KeyboardInterrupt):
            publisher.publish([new])

    assert not old_path.exists()
    old_path.write_text("owner's notes", "utf-8")
    publisher.publish([new])
    assert old_path.read_text("utf-8") == "owner's notes"
    assert json.loads(publisher.manifest_path.read_text("utf-8")) == {
        f"{new.title}.md": new.content_hash
    }


def test_file_publisher_discards_a_create_interrupted_before_recording_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    publisher = FilePublisher(tmp_path, CHAT_ID)
    replace = Path.replace

    def interrupt_journal(path: Path, target: Path) -> Path:
        if target.name == "pending.json":
            raise KeyboardInterrupt
        return replace(path, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt_journal)
        with pytest.raises(KeyboardInterrupt):
            publisher.publish([_doc("Engine")])

    assert list(tmp_path.glob("*.md")) == []
    new = _doc("Tyres")
    assert publisher.publish([new]).created == [new.title]
    assert list(tmp_path.glob("*.work")) == []
    assert {p.name for p in tmp_path.glob("*.md")} == {f"{new.title}.md"}


@pytest.mark.parametrize("removed", ["document.tmp", "pending.json"])
def test_file_publisher_recovers_a_reinstall_interrupted_while_clearing_its_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, removed: str
) -> None:
    publisher = FilePublisher(tmp_path, CHAT_ID)
    document = _doc("Engine")
    path = tmp_path / f"{document.title}.md"
    publisher.publish([document])
    path.unlink()  # the owner deletes a published file; its content is unchanged
    unlink = Path.unlink

    def interrupt_after_unlink(self: Path, missing_ok: bool = False) -> None:
        unlink(self, missing_ok=missing_ok)
        if self.name == removed:
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", interrupt_after_unlink)
        with pytest.raises(KeyboardInterrupt):
            publisher.publish([document])

    assert path.read_text("utf-8") == document.content
    report = FilePublisher(tmp_path, CHAT_ID).publish([document])
    assert report.unchanged == [document.title]
    assert json.loads(publisher.manifest_path.read_text("utf-8")) == {
        path.name: document.content_hash
    }
    assert list(tmp_path.glob("*.work")) == []


def test_file_publisher_wont_adopt_a_foreign_file_after_preparing_a_create(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    publisher = FilePublisher(tmp_path, CHAT_ID)
    document = _doc("Engine")

    def interrupt_link(path: Path, target: Path) -> None:
        path.write_text(
            document.content, "utf-8"
        )  # even identical bytes do not establish ownership
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(Path, "hardlink_to", interrupt_link)
        with pytest.raises(KeyboardInterrupt):
            publisher.publish([document])

    with pytest.raises(SarafanError, match="files sarafan did not write"):
        publisher.publish([document])
    assert not publisher.manifest_path.exists()
    assert (tmp_path / f"{document.title}.md").read_text("utf-8") == document.content
    assert list(tmp_path.glob("*.work")) == []


def test_file_publisher_ignores_paths_in_a_tampered_manifest(tmp_path: Path) -> None:
    out = tmp_path / "docs"
    out.mkdir()
    outside = tmp_path / "keep.md"
    outside.write_text("x", "utf-8")
    (out / "keep.txt").write_text("x", "utf-8")
    (out / MANIFEST).write_text(json.dumps({"../keep.md": "h", "keep.txt": "h"}), encoding="utf-8")
    FilePublisher(out, CHAT_ID).publish([_doc("Engine")])
    assert outside.exists()
    assert (out / "keep.txt").exists()


def test_chats_share_a_folder_without_touching_each_others_files(tmp_path: Path) -> None:
    out = tmp_path / "docs"
    FilePublisher(out, CHAT_ID).publish([_doc("Engine")])
    other = Document(
        key="Engine",
        title_prefix="Other Club — ",
        topic="Engine",
        content="# Other Club — Engine\n",
        upload="",
        content_hash="h",
        cards=1,
    )
    report = FilePublisher(out, 5678).publish([other])
    assert (report.created, report.removed) == (["Other Club — Engine"], 0)
    assert (out / "Example Club — Engine.md").exists()
    assert (out / "Other Club — Engine.md").exists()
    assert FilePublisher(out, CHAT_ID).publish([_doc("Engine")]).unchanged == [
        "Example Club — Engine"
    ]


def test_file_publisher_respects_another_chats_manifest_when_its_file_is_missing(
    tmp_path: Path,
) -> None:
    document = _doc("Engine")
    owner = FilePublisher(tmp_path, CHAT_ID)
    owner.publish([document])
    path = tmp_path / f"{document.title}.md"
    path.unlink()
    with pytest.raises(SarafanError, match="files sarafan did not write"):
        FilePublisher(tmp_path, CHAT_ID + 1).publish([document])
    assert not path.exists()
    assert owner.publish([document]).replaced == [document.title]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows symlinks require privileges")
def test_file_publisher_refuses_a_symlink_in_place_of_an_owned_file(tmp_path: Path) -> None:
    publisher = FilePublisher(tmp_path, CHAT_ID)
    old, new = _doc("Engine"), _doc("Engine", "new")
    publisher.publish([old])
    path = tmp_path / f"{old.title}.md"
    path.unlink()
    target = tmp_path / "owner.txt"
    path.symlink_to(target)
    with pytest.raises(SarafanError, match="is not a regular file"):
        publisher.publish([new])
    assert path.is_symlink()
    assert not target.exists()


def test_file_publisher_reports_unavailable_hard_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    publisher = FilePublisher(tmp_path, CHAT_ID)
    document = _doc("Engine")

    def unsupported(path: Path, target: Path) -> None:
        raise OSError("operation not supported")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "hardlink_to", unsupported)
        with pytest.raises(SarafanError, match="Local publication requires hard links"):
            publisher.publish([document])
    assert list(tmp_path.glob("*.md")) == []
    assert publisher.publish([document]).created == [document.title]


def test_file_publisher_never_overwrites_a_file_it_did_not_write(tmp_path: Path) -> None:
    out = tmp_path / "docs"
    out.mkdir()
    mine = out / "Example Club — Engine.md"
    mine.write_text("the owner's notes", "utf-8")
    with pytest.raises(SarafanError, match="files sarafan did not write"):
        FilePublisher(out, CHAT_ID).publish([_doc("Tyres"), _doc("Engine")])
    assert mine.read_text("utf-8") == "the owner's notes"
    assert not (out / "Example Club — Tyres.md").exists()
    assert list(out.glob("*.work")) == []


def test_file_publisher_errors(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("x", "utf-8")
    with pytest.raises(SarafanError, match="cannot write documents"):
        FilePublisher(tmp_path / "file", CHAT_ID).publish([_doc("Engine")])
    out = tmp_path / "docs"
    out.mkdir()
    (out / MANIFEST).write_text("[1, 2]", "utf-8")
    with pytest.raises(SarafanError, match="not a sarafan manifest"):
        FilePublisher(out, CHAT_ID).publish([_doc("Engine")])
    (out / MANIFEST).write_text("{", "utf-8")
    with pytest.raises(SarafanError, match="not a sarafan manifest"):
        FilePublisher(out, CHAT_ID).publish([_doc("Engine")])
    with pytest.raises(SarafanError, match="the same file"):
        FilePublisher(tmp_path / "other", CHAT_ID).publish([_doc("A:B"), _doc("A/B")])


# open-notebook


@pytest.fixture
def store(tmp_path: Path) -> Iterator[Store]:
    with Store.open(tmp_path / "state.sqlite", CHAT_ID) as s:
        yield s


class Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps = 0

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps += 1
        self.now += seconds


def _publisher(
    client: OpenNotebookClient, store: Store, *, timeout: float = 60.0
) -> OpenNotebookPublisher:
    clock = Clock()
    return OpenNotebookPublisher(
        client,
        store,
        notebook=NOTEBOOK,
        description="Owners of one car model",
        waiter=Waiter(timeout=timeout, sleep=clock.sleep, clock=clock),
        now=lambda: dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
    )


def _states(store: Store) -> dict[str, tuple[str, str]]:
    return {s.source_id: (s.document_key, s.state) for s in store.load_sources()}


def test_publish_creates_waits_and_records(store: Store) -> None:
    fake = FakeOpenNotebook()
    with serve(fake), OpenNotebookClient(URL) as client:
        report = _publisher(client, store).publish([_doc("Engine"), _doc("Tyres")])
    assert report.created == ["Example Club — Engine", "Example Club — Tyres"]
    assert report.warnings == []
    [(notebook_id, name)] = fake.notebooks.items()
    assert name == NOTEBOOK
    sources = fake.in_notebook(notebook_id)
    assert [s.title for s in sources] == ["Example Club — Engine", "Example Club — Tyres"]
    assert all(s.chunks == 2 for s in sources)
    assert sorted(_states(store).values()) == [("Engine", "live"), ("Tyres", "live")]
    assert {s.notebook_id for s in store.load_sources()} == {notebook_id}


def test_republish_changes_only_what_changed_and_deletes_only_its_own(store: Store) -> None:
    fake = FakeOpenNotebook()
    notebook_id = fake.add_notebook(NOTEBOOK)
    theirs = fake.add_source(notebook_id)
    fake.add_notebook("Bikes")  # another notebook, never touched
    with serve(fake), OpenNotebookClient(URL) as client:
        _publisher(client, store).publish([_doc("Engine"), _doc("Tyres"), _doc("Paint")])
        before = {s.document_key: s.source_id for s in store.load_sources()}
        fake.deleted.clear()
        report = _publisher(client, store).publish([_doc("Engine"), _doc("Tyres", "Winter")])
    assert report.unchanged == ["Example Club — Engine"]
    assert report.replaced == ["Example Club — Tyres"]
    assert report.removed == 1  # the Paint document is gone
    assert report.removed_documents == ["Paint"]
    assert sorted(fake.deleted) == sorted([before["Tyres"], before["Paint"]])
    after = {s.document_key: s.source_id for s in store.load_sources()}
    assert after["Engine"] == before["Engine"]
    assert after["Tyres"] not in before.values()
    assert set(after) == {"Engine", "Tyres"}
    assert theirs in fake.sources
    assert "Winter" in fake.sources[after["Tyres"]].content
    # The old source went only after the new one was embedded.
    calls = fake.calls
    assert calls.index(f"DELETE /sources/{before['Tyres']}") > calls.index("POST /embed")


def test_existing_notebook_is_reused_and_duplicates_refused(store: Store) -> None:
    fake = FakeOpenNotebook()
    notebook_id = fake.add_notebook(NOTEBOOK)
    with serve(fake), OpenNotebookClient(URL) as client:
        _publisher(client, store).publish([_doc("Engine")])
        assert list(fake.notebooks) == [notebook_id]
        fake.add_notebook(NOTEBOOK)
        with pytest.raises(SarafanError, match="2 open-notebook notebooks are named 'Cars'"):
            _publisher(client, store).publish([_doc("Engine")])


def test_preflight(store: Store) -> None:
    fake = FakeOpenNotebook(chat_model=None)
    with serve(fake), OpenNotebookClient(URL) as client:
        report = _publisher(client, store).publish([_doc("Engine")])
        assert report.warnings == [
            "open-notebook has no default chat model: search works, chat and ask do not"
        ]
        fake.embedding_model = None
        with pytest.raises(SarafanError, match="no default embedding model"):
            _publisher(client, store).publish([_doc("Engine")])


def test_source_deleted_by_hand_or_moved_notebook_is_published_again(store: Store) -> None:
    fake = FakeOpenNotebook()
    with serve(fake), OpenNotebookClient(URL) as client:
        _publisher(client, store).publish([_doc("Engine"), _doc("Tyres")])
        by_key = {s.document_key: s for s in store.load_sources()}
        del fake.sources[by_key["Engine"].source_id]  # the owner deleted it
        # A source recorded for another notebook (the name in sarafan.toml changed).
        store.save_source(by_key["Tyres"].model_copy(update={"notebook_id": "notebook:old"}))
        report = _publisher(client, store).publish([_doc("Engine"), _doc("Tyres")])
    assert report.replaced == ["Example Club — Engine", "Example Club — Tyres"]
    assert by_key["Tyres"].source_id in fake.deleted
    assert len(store.load_sources()) == 2


def test_failed_embedding_removes_the_new_source_and_keeps_the_old(store: Store) -> None:
    fake = FakeOpenNotebook()
    with serve(fake), OpenNotebookClient(URL) as client:
        _publisher(client, store).publish([_doc("Engine")])
        [old] = store.load_sources()
        fake.job_success = False
        assert re.search(
            "embedding 'Example Club — Engine' failed",
            _publisher(client, store).publish([_doc("Engine", "0W-30")]).stopped,
        )
        assert store.load_sources() == [old]
        assert old.source_id in fake.sources
        assert len(fake.sources) == 1  # the new one is deleted again

        fake.job_success, fake.job_statuses = True, ["queued", "failed"]
        assert re.search(
            "failed: failed", _publisher(client, store).publish([_doc("Engine", "0W-30")]).stopped
        )
        fake.job_statuses, fake.processing = ["completed"], ["running", "failed"]
        assert re.search(
            "could not process",
            _publisher(client, store).publish([_doc("Engine", "0W-30")]).stopped,
        )
        assert store.load_sources() == [old]
        assert list(fake.sources) == [old.source_id]


def test_timeout_keeps_the_source_pending_until_open_notebook_is_done(store: Store) -> None:
    fake = FakeOpenNotebook(processing=["running"])
    with serve(fake), OpenNotebookClient(URL) as client:
        assert re.search(
            "gave up waiting for the processing",
            _publisher(client, store, timeout=5).publish([_doc("Engine")]).stopped,
        )
        [first] = store.load_sources()
        assert (first.state, first.embed_command) == ("pending", None)
        assert first.source_id in fake.sources

        fake.processing = ["completed"]
        fake.job_statuses = ["running"]
        assert re.search(
            "gave up waiting for the embedding",
            _publisher(client, store, timeout=5).publish([_doc("Engine")]).stopped,
        )
        assert first.source_id in fake.deleted  # embedding never started: safe to delete
        [second] = store.load_sources()
        assert second.state == "pending"
        assert second.embed_command is not None
        assert fake.jobs[second.embed_command].source_id == second.source_id

        # Its job still runs: deleting the source now would orphan the chunks.
        fake.job_statuses = ["completed"]
        # Nor is the document uploaded once more while that upload may still land.
        report = _publisher(client, store).publish([_doc("Engine")])
        assert (report.created, report.left, report.waiting) == (
            [],
            ["Example Club — Engine"],
            ["Engine"],
        )
        assert (report.cleaned, report.adopted) == (0, 0)
        assert report.warnings == [
            f"source {second.source_id} of 'Engine' from an interrupted run may still be "
            "being embedded (job running); it stays pending until a later run finds that "
            "over"
        ]
        assert second.source_id in fake.sources
        assert [s.state for s in store.load_sources()] == ["pending"]
        assert len(fake.jobs) == 1  # nothing embedded twice

        assert second.embed_command is not None
        fake.jobs[second.embed_command].statuses = ["completed"]
        fake.calls.clear()
        again = _publisher(client, store).publish([_doc("Engine")])
        # The job is asked about once: a second ask could fail on its own.
        assert sum(c.startswith("GET /commands/jobs/") for c in fake.calls) == 1
    # Its job finished with the current text: taken, not embedded once more.
    assert (again.adopted, again.cleaned, again.unchanged) == (1, 0, ["Example Club — Engine"])
    assert len(fake.jobs) == 1
    [live] = store.load_sources()
    assert live.state == "live"
    assert list(fake.sources) == [live.source_id]


def _pending(store: Store, source_id: str, notebook_id: str, command: str) -> None:
    store.save_source(
        PublishedSource(
            chat_id=CHAT_ID,
            source_id=source_id,
            document_key="Engine",
            notebook_id=notebook_id,
            content_hash="h",
            state="pending",
            published_at=dt.datetime(2025, 1, 1, tzinfo=dt.UTC),
            embed_command=command,
        )
    )


@pytest.mark.parametrize("error", [503, 502, 500, "timeout"])
def test_pending_source_is_kept_when_its_job_cannot_be_asked_about(
    store: Store, error: int | str
) -> None:
    fake = FakeOpenNotebook()
    notebook_id = fake.add_notebook(NOTEBOOK)
    left = fake.add_source(notebook_id, "Example Club — Engine")
    fake.jobs["command:busy"] = FakeJob(left, ["running"])
    _pending(store, left, notebook_id, "command:busy")
    fake.job_errors = [error, error] if error == "timeout" else [error]
    with serve(fake), OpenNotebookClient(URL) as client:
        report = _publisher(client, store).publish([_doc("Engine")])
    assert f"source {left} of 'Engine'" in report.warnings[0]
    assert "job status unavailable" in report.warnings[0]
    assert left in fake.sources
    assert left not in fake.deleted
    assert sorted(s.state for s in store.load_sources()) == ["live", "pending"]


def test_pending_source_whose_job_open_notebook_forgot(store: Store) -> None:
    fake = FakeOpenNotebook()
    notebook_id = fake.add_notebook(NOTEBOOK)
    embedded = fake.add_source(notebook_id, "Example Club — Engine")  # 3 chunks
    unembedded = fake.add_source(notebook_id, "Example Club — Engine")
    fake.sources[unembedded].chunks = 0
    # open-notebook answers 500 "Failed to fetch job status" for all three.
    _pending(store, embedded, notebook_id, "command:forgotten-1")
    _pending(store, unembedded, notebook_id, "command:forgotten-2")
    _pending(store, "source:already-gone", notebook_id, "command:forgotten-3")
    with serve(fake), OpenNotebookClient(URL) as client:
        report = _publisher(client, store).publish([_doc("Engine")])
    assert report.cleaned == 2  # the embedded one (other text) and the one already gone
    assert embedded in fake.deleted
    assert unembedded in fake.sources  # its job may not have written yet
    assert report.warnings == [
        f"source {unembedded} of 'Engine' from an interrupted run may still be being "
        "embedded (open-notebook no longer knows its job, and it has no chunks yet); it "
        "stays pending until a later run finds that over"
    ]
    assert sorted((s.source_id == unembedded, s.state) for s in store.load_sources()) == [
        (False, "live"),
        (True, "pending"),
    ]


def test_an_embedding_job_open_notebook_forgets_while_waiting_keeps_the_source(
    store: Store,
) -> None:
    fake = FakeOpenNotebook(forget_jobs=True)
    with (
        serve(fake),
        OpenNotebookClient(URL) as client,
        pytest.raises(SarafanError, match="does not know the embedding job"),
    ):
        _publisher(client, store).publish([_doc("Engine")])
    [source] = store.load_sources()
    assert source.state == "pending"
    assert source.source_id in fake.sources


def test_no_embedded_chunks_after_the_job_is_a_failure(store: Store) -> None:
    fake = FakeOpenNotebook()
    with serve(fake), OpenNotebookClient(URL) as client:
        publisher = _publisher(client, store)
        real_chunks = client.embedded_chunks
        client.embedded_chunks = lambda source_id: 0  # type: ignore[method-assign]
        assert re.search("no embedded chunks", publisher.publish([_doc("Engine")]).stopped)
        client.embedded_chunks = real_chunks  # type: ignore[method-assign]
    assert store.load_sources() == []
    assert fake.sources == {}


def test_successful_job_reporting_zero_chunks_is_rejected(
    store: Store, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeOpenNotebook()
    with serve(fake), OpenNotebookClient(URL) as client:
        real_job = client.job

        def report_zero(command: str) -> Job | None:
            job = real_job(command)
            if job is not None and job.status == "completed":
                return dataclasses.replace(job, chunks=0)
            return job

        monkeypatch.setattr(client, "job", report_zero)
        report = _publisher(client, store).publish([_doc("Engine")])
    assert "no chunks" in report.stopped
    assert store.load_sources() == []
    assert fake.sources == {}


def test_stored_source_already_gone_is_forgotten(store: Store) -> None:
    store.save_source(
        PublishedSource(
            chat_id=CHAT_ID,
            source_id="source:gone",
            document_key="Old topic",
            notebook_id="notebook:x",
            content_hash="h",
            state="live",
            published_at=dt.datetime(2025, 1, 1, tzinfo=dt.UTC),
        )
    )
    fake = FakeOpenNotebook()
    with serve(fake), OpenNotebookClient(URL) as client:
        report = _publisher(client, store).publish([_doc("Engine")])
    assert report.removed == 1
    assert [s.document_key for s in store.load_sources()] == ["Engine"]


# The command, on the synthetic chat with the committed model answers


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The synthetic chat with its cards extracted from the committed eval answers."""
    workdir = tmp_path_factory.mktemp("synthetic")
    cache = Path(__file__).parents[1] / "evals" / CACHE_FILE
    run_public_eval(workdir / "chat", cache)
    return workdir / "chat" / "result.json"


def _copy_chat(export: Path, tmp_path: Path) -> Path:
    target = tmp_path / "chat"
    shutil.copytree(export.parent, target)
    return target / export.name


def test_publish_command_to_files(
    synthetic: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    export = _copy_chat(synthetic, tmp_path)
    out = tmp_path / "docs"
    result = CliRunner().invoke(app, ["publish", str(export), "--to-dir", str(out)])
    assert result.exit_code == 0, result.output
    assert "documents: 5 from 88 cards" in result.output
    assert "5 new, 0 changed, 0 unchanged, 0 removed" in result.output
    files = sorted(p.name for p in out.glob("*.md"))
    assert len(files) == 5
    assert any(name.endswith("— Misc.md") for name in files)
    for path in out.glob("*.md"):
        content = path.read_text("utf-8")
        assert content.startswith('---\nsource: "telegram"\n')
        assert "user_" not in content
        blocks = content.count("\n## ")
        assert f"\ncards: {blocks}\n" in content  # one `##` block per card
    again = CliRunner().invoke(app, ["publish", str(export), "--to-dir", str(out)])
    assert "0 new, 0 changed, 5 unchanged, 0 removed" in again.output

    # Topics below the new minimum move into Misc: their files are removed, by name.
    config = export.parent / "sarafan.toml"
    config.write_text(
        config.read_text("utf-8").replace("topic_min_cards = 10", "topic_min_cards = 14"),
        "utf-8",
    )
    merged = CliRunner().invoke(app, ["publish", str(export), "--to-dir", str(out)])
    assert merged.exit_code == 0, merged.output
    removed = [line for line in merged.output.splitlines() if line.startswith("  removed: ")]
    assert removed
    assert f"{len(removed)} removed" in merged.output
    assert all(not (out / (line.removeprefix("  removed: ") + ".md")).exists() for line in removed)


def test_publish_command_to_open_notebook(
    synthetic: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    export = _copy_chat(synthetic, tmp_path)
    monkeypatch.setenv("OPEN_NOTEBOOK_URL", URL)
    monkeypatch.setattr("sarafan.publish.POLL_SECONDS", 0.0)
    fake = FakeOpenNotebook(chat_model=None)
    with serve(fake):
        result = CliRunner().invoke(app, ["publish", str(export)])
    assert result.exit_code == 0, result.output
    assert "warning: open-notebook has no default chat model" in result.output
    notebook = load_config(export.parent / "sarafan.toml").publish.notebook
    assert f"published to notebook {notebook!r} at {URL}: 5 new" in result.output
    assert len(fake.sources) == 5
    assert all(s.chunks > 0 for s in fake.sources.values())


def test_publish_command_in_parts(
    synthetic: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    export = _copy_chat(synthetic, tmp_path)
    monkeypatch.setenv("OPEN_NOTEBOOK_URL", URL)
    monkeypatch.setattr("sarafan.publish.POLL_SECONDS", 0.0)
    config = export.parent / "sarafan.toml"
    text = config.read_text("utf-8")
    assert "\n[publish]\n" in text
    assert "embed_timeout = 900.0" in text
    config.write_text(text.replace("[publish]\n", "[publish]\ndocuments_per_run = 2\n"), "utf-8")
    fake = FakeOpenNotebook()
    with serve(fake):
        first = CliRunner().invoke(app, ["publish", str(export)])
        assert first.exit_code == 0, first.output
        assert ": 2 new, 0 changed, 0 unchanged" in first.output
        assert "3 changed documents left (limit 2): run the same command again" in first.output
        only = CliRunner().invoke(app, ["publish", str(export), "--only", "MISC", "--limit", "9"])
        assert ": 1 new, 0 changed, 0 unchanged" in only.output
        assert "left as they are: 4 documents outside --only 'MISC'" in only.output
        fake.job_success = False
        stopped = CliRunner().invoke(app, ["publish", str(export)])
        assert stopped.exit_code == 1
        assert "embedding " in stopped.output
        assert " failed: Embedding count mismatch" in stopped.output
        assert "stopped, embedding failed or timed out: embedding " in stopped.output
        assert "Published 0 documents, 2 left" in stopped.output
        assert "run the same command again later" in stopped.output
        fake.job_success = True
        rest = CliRunner().invoke(app, ["publish", str(export)])
        assert ": 2 new, 0 changed, 3 unchanged" in rest.output
        assert "left" not in rest.output
    assert len(fake.sources) == 5


def test_publish_command_errors(
    synthetic: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    export = _copy_chat(synthetic, tmp_path)
    monkeypatch.setenv("OPEN_NOTEBOOK_URL", URL)
    fake = FakeOpenNotebook(embedding_model=None)
    with serve(fake):
        result = CliRunner().invoke(app, ["publish", str(export)])
    assert result.exit_code == 1
    assert "error: open-notebook at http://open-notebook.test has no default embedding" in (
        result.output
    )
    # Topics changed since extraction: no unit has current cards.
    config = export.parent / "sarafan.toml"
    config.write_text(
        config.read_text("utf-8").replace("topics = [", 'topics = [\n    "New topic",'), "utf-8"
    )
    to_dir = ["--to-dir", str(tmp_path / "d")]
    result = CliRunner().invoke(app, ["publish", str(export), *to_dir])
    assert result.exit_code == 1
    assert "cards results are missing or out of date; run `sarafan cards` first" in result.output
    assert not (tmp_path / "d").exists()
    result = CliRunner().invoke(app, ["publish", str(export), *to_dir, "--partial"])
    assert result.exit_code == 1
    assert "cards results are missing or out of date; run `sarafan cards` first" in result.output
    assert not (tmp_path / "d").exists()


def test_publish_command_interrupted(
    synthetic: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    export = _copy_chat(synthetic, tmp_path)

    def interrupt(self: FilePublisher, documents: object, selection: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(FilePublisher, "publish", interrupt)
    result = CliRunner().invoke(app, ["publish", str(export), "--to-dir", str(tmp_path / "d")])
    assert result.exit_code == 130
    assert "a half-published one is deleted by the next run" in result.output


def test_publish_command_warns_about_named_cards(
    synthetic: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    export = _copy_chat(synthetic, tmp_path)
    original = build_documents

    def with_a_named_card(*args: Any, **kwargs: Any) -> Documents:
        built = original(*args, **kwargs)
        built.named = 1
        return built

    monkeypatch.setattr("sarafan.pipeline.build_documents", with_a_named_card)
    result = CliRunner().invoke(app, ["publish", str(export), "--to-dir", str(tmp_path / "d")])
    assert result.exit_code == 0, result.output
    assert "warning: 1 cards name a participant and are left out" in result.output


def test_notebook_check_cleans_up_after_itself() -> None:
    fake = FakeOpenNotebook()
    theirs = fake.add_source(fake.add_notebook(NOTEBOOK))
    clock = Clock()
    with serve(fake), OpenNotebookClient(URL) as client:
        check = run_notebook_check(client, Waiter(sleep=clock.sleep, clock=clock))
        assert check.chunks == 1
        assert check.notebook.startswith("sarafan-check-")
        assert check.warnings == []
        assert list(fake.notebooks.values()) == [NOTEBOOK]
        assert list(fake.sources) == [theirs]

        fake.job_success = False
        with pytest.raises(SarafanError, match=r"embedding 'sarafan-check-.* failed"):
            run_notebook_check(client, Waiter(sleep=clock.sleep, clock=clock))
    assert list(fake.notebooks.values()) == [NOTEBOOK]
    assert list(fake.sources) == [theirs]


def test_notebook_check_leaves_a_source_whose_embedding_may_still_run() -> None:
    fake = FakeOpenNotebook(job_statuses=["running"])
    clock = Clock()
    with serve(fake), OpenNotebookClient(URL) as client:
        with pytest.raises(SarafanError, match="are left in place"):
            run_notebook_check(client, Waiter(timeout=5, sleep=clock.sleep, clock=clock))
        assert len(fake.sources) == 1
        assert len(fake.notebooks) == 1
        fake.processing = ["running"]
        fake.notebooks.clear()
        fake.sources.clear()
        with pytest.raises(SarafanError, match="gave up waiting for the processing"):
            run_notebook_check(client, Waiter(timeout=5, sleep=clock.sleep, clock=clock))
    assert fake.sources == {}  # no embedding job yet: cleaned up
    assert fake.notebooks == {}


def test_notebook_check_command(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPEN_NOTEBOOK_URL", URL)
    monkeypatch.setattr("sarafan.publish.POLL_SECONDS", 0.0)
    fake = FakeOpenNotebook(chat_model=None)
    with serve(fake):
        result = CliRunner().invoke(app, ["notebook-check"])
        assert result.exit_code == 0, result.output
        assert "warning: open-notebook has no default chat model" in result.output
        assert "embedded (1 chunks) and deleted" in result.output
        fake.embedding_model = None
        failed = CliRunner().invoke(app, ["notebook-check"])
    assert failed.exit_code == 1
    assert "no default embedding model" in failed.output
    assert fake.notebooks == {}


def test_publish_and_stats_list_cards_mentioning_a_participant(
    synthetic: Path, tmp_path: Path
) -> None:
    export = _copy_chat(synthetic, tmp_path)
    with Store.open(export.parent / ".sarafan" / "state.sqlite", 1000000001) as store:
        first = store.load_candidates("windows", PROMPT_KEY)[0]
        words = first.card.question.rstrip("?").split()
        known = max(p.number for p in store.load_pseudonyms())
        store.save_pseudonyms(
            [Pseudonym(key="user999", number=known + 1, name=" ".join(words[:2]))]
        )
    card_id = f"1000000001:{first.card.anchor_id}"
    to_dir = ["--to-dir", str(tmp_path / "d")]
    result = CliRunner().invoke(app, ["publish", str(export), *to_dir])
    assert result.exit_code == 0, result.output
    assert "warning: cards mentioning a participant: " in result.output
    assert card_id in result.output
    assert "left out; set publish_mentions = true" in result.output
    left_out = int(result.output.split("documents: ")[1].split(" from ")[1].split()[0])
    assert left_out < 88
    stats = CliRunner().invoke(app, ["stats", str(export)])
    assert "  current cards: 88, mentioning a participant: " in stats.output
    assert "mentioning a participant: 0" not in stats.output
    assert card_id in stats.output

    config = export.parent / "sarafan.toml"
    config.write_text(
        config.read_text("utf-8").replace("publish_mentions = false", "publish_mentions = true"),
        "utf-8",
    )
    allowed = CliRunner().invoke(app, ["publish", str(export), *to_dir])
    assert "published (publish_mentions = true)" in allowed.output
    assert "documents: 5 from 88 cards" in allowed.output


def test_publish_names_the_people_of_each_card(synthetic: Path, tmp_path: Path) -> None:
    export = _copy_chat(synthetic, tmp_path)
    config = export.parent / "sarafan.toml"
    assert "publish_authors = false" in config.read_text("utf-8")
    config.write_text(
        config.read_text("utf-8").replace("publish_authors = false", "publish_authors = true"),
        "utf-8",
    )
    out = tmp_path / "docs"
    result = CliRunner().invoke(app, ["publish", str(export), "--to-dir", str(out)])
    assert result.exit_code == 0, result.output
    assert "documents: 5 from 88 cards" in result.output
    with Store.open(export.parent / ".sarafan" / "state.sqlite", 1000000001) as store:
        names = {p.name or "deleted account" for p in store.load_pseudonyms()}
    lines = [
        line
        for path in out.glob("*.md")
        for line in path.read_text("utf-8").splitlines()
        if line.startswith("People: ")
    ]
    counter = chunk_counter()
    assert f"(tokens counted {counter.name})" in result.output
    if counter.exact:
        assert len(lines) == 88  # the synthetic cards are small: every one has room
    else:  # the bound leaves the line out of the cards it cannot prove fit
        assert 0 < len(lines) < 88
    assert all(line.count(" (asked, ") + line.count(" (reported, ") == 1 for line in lines)
    missing = [line for line in lines if not any(f"{name} (" in line for name in names)]
    assert not missing, (missing[:3], sorted(names)[:10])


def test_publish_requires_partial_after_window_failure(synthetic: Path, tmp_path: Path) -> None:
    export = _copy_chat(synthetic, tmp_path)
    chat_id = load_config(export.parent / "sarafan.toml").chat.id
    out = tmp_path / "d"
    runner = CliRunner()
    command = ["publish", str(export), "--to-dir", str(out)]
    full = runner.invoke(app, command)
    assert full.exit_code == 0, full.output
    assert "documents: 5 from 88 cards" in full.output
    previous = {path.name: path.read_bytes() for path in out.iterdir()}
    manifest_name = MANIFEST_FILE.format(chat_id=chat_id)
    assert manifest_name in previous

    with Store.open(export.parent / ".sarafan" / "state.sqlite", chat_id) as store:
        candidates = store.load_candidates("windows", PROMPT_KEY)
        result = store.load_unit_results("windows", PROMPT_KEY)[candidates[0].unit_id]
        store.save_unit_result(
            "windows",
            result.unit_id,
            prompt_version=PROMPT_KEY,
            content_hash=result.content_hash,
            request_hash=result.request_hash,
            status="failed",
            reason="synthetic extraction error",
        )

    refused = runner.invoke(app, command)
    assert refused.exit_code == 1, refused.output
    assert "error: failed windows in `sarafan cards`: 1" in refused.output
    assert "run `sarafan cards` again" in refused.output
    hint = shlex.join(["sarafan", "publish", str(export), "--to-dir", str(out), "--partial"])
    assert f"`{hint}`" in refused.output
    assert {path.name: path.read_bytes() for path in out.iterdir()} == previous

    fake = FakeOpenNotebook()
    with serve(fake):
        remote = runner.invoke(app, ["publish", str(export), "--url", URL])
    assert remote.exit_code == 1, remote.output
    assert "error: failed windows in `sarafan cards`: 1" in remote.output
    assert f"`sarafan publish {export} --url {URL} --partial`" in remote.output
    assert fake.calls == []

    partial = runner.invoke(app, [*command, "--partial"])
    assert partial.exit_code == 0, partial.output
    assert "warning: failed windows in `sarafan cards`: 1" in partial.output
    published = sum(path.read_text("utf-8").count("\n## ") for path in out.glob("*.md"))
    assert 0 < published < 88
    assert (out / manifest_name).read_bytes() != previous[manifest_name]

    cache = Path(__file__).parents[1] / "evals" / CACHE_FILE
    retry = runner.invoke(app, ["cards", str(export), "--replay", str(cache)])
    assert retry.exit_code == 0, retry.output
    restored = runner.invoke(app, command)
    assert restored.exit_code == 0, restored.output
    assert "documents: 5 from 88 cards" in restored.output
    assert (out / manifest_name).read_bytes() == previous[manifest_name]


def test_a_create_cut_off_after_the_server_stored_it_is_found_by_title_and_text(
    store: Store,
) -> None:
    fake = FakeOpenNotebook()
    notebook_id = fake.add_notebook(NOTEBOOK)
    for n in range(100):  # a full page of other sources: the lookup pages on
        fake.add_source(notebook_id, f"Other source {n}")
    # The owner's own source with the same title but other text: never taken.
    owners = fake.add_source(notebook_id, "Example Club — Engine", "the owner's notes")
    broken = fake.add_source(notebook_id, "Example Club — Engine", "never processed")
    fake.sources[broken].processing = ["failed"]  # an unprocessed lookalike: not taken
    with serve(fake), OpenNotebookClient(URL) as client:
        _publisher(client, store).publish([_doc("Engine")])
        [old] = store.load_sources()
        fake.lost_creates = 1
        report = _publisher(client, store).publish([_doc("Engine", "0W-30")])
        assert report.replaced == ["Example Club — Engine"]
        [new] = store.load_sources()
        assert new.source_id not in {old.source_id, owners}
        assert fake.sources[new.source_id].content == _doc("Engine", "0W-30").upload
        assert old.source_id in fake.deleted
        assert owners in fake.sources
        assert broken in fake.sources

        fake.failed_creates = 1  # nothing stored: only the owner's source has the title
        with pytest.raises(SarafanError, match="500: Error creating source"):
            _publisher(client, store).publish([_doc("Engine", "5W-40")])
        assert store.load_sources() == [new]

        # Still processing when the create broke off: waited for, then compared.
        fake.processing = ["queued", "running", "completed"]
        fake.lost_creates = 1
        report = _publisher(client, store).publish([_doc("Engine", "5W-40")])
        assert report.replaced == ["Example Club — Engine"]
        [newest] = store.load_sources()

        # Two unrecorded sources with the same title and text: touch neither.
        fake.processing = ["completed"]
        fake.add_source(notebook_id, "Example Club — Engine", _doc("Engine", "5W-30").upload)
        fake.lost_creates = 1
        before = set(fake.sources)
        with pytest.raises(SarafanError, match="2 unrecorded sources with its title and text"):
            _publisher(client, store).publish([_doc("Engine", "5W-30")])
        assert store.load_sources() == [newest]
        assert owners in fake.sources
        assert set(fake.sources) == before | {max(fake.sources)}


def test_publish_refuses_a_mixed_state_unless_partial(synthetic: Path, tmp_path: Path) -> None:
    export = _copy_chat(synthetic, tmp_path)
    to_dir = ["--to-dir", str(tmp_path / "d")]
    full = CliRunner().invoke(app, ["publish", str(export), *to_dir])
    assert "documents: 5 from 88 cards" in full.output
    # Three windows out of date (as after a `cards` run that stopped early).
    with Store.open(export.parent / ".sarafan" / "state.sqlite", 1000000001) as store:
        store.conn.execute(
            "UPDATE unit_results SET content_hash = 'stale' WHERE unit_id IN "
            "(SELECT unit_id FROM unit_results ORDER BY unit_id LIMIT 3)"
        )
        store.conn.commit()
    refused = CliRunner().invoke(app, ["publish", str(export), *to_dir])
    assert refused.exit_code == 1
    assert "error: 3 of 31 windows have no current cards" in refused.output
    retry = shlex.join(["sarafan", "publish", str(export), *to_dir, "--partial"])
    assert f"run `sarafan cards` first, or `{retry}`" in refused.output
    assert "unchanged" not in refused.output  # nothing was touched

    partial = CliRunner().invoke(app, ["publish", str(export), *to_dir, "--partial"])
    assert partial.exit_code == 0, partial.output
    assert "warning: 3 of 31 windows have no current cards; publishing the rest" in (partial.output)
    published = int(partial.output.split(" from ")[1].split()[0])
    assert 0 < published < 88


def test_publish_uses_merged_cards_only_when_asked_to(synthetic: Path, tmp_path: Path) -> None:
    """The eval chat has dedup results; publish ignores them unless use_dedup is on."""
    export = _copy_chat(synthetic, tmp_path)
    to_dir = ["--to-dir", str(tmp_path / "d")]
    plain = CliRunner().invoke(app, ["publish", str(export), *to_dir])
    assert "documents: 5 from 88 cards" in plain.output
    assert "dedup results are not used (use_dedup = false in sarafan.toml)" in plain.stderr
    stats = CliRunner().invoke(app, ["stats", str(export)]).output
    assert "dedup (experimental), not used (use_dedup = false)" in stats
    assert "  merged cards: 13 in place of 27; cards 88 -> 74" in stats
    config = export.parent / "sarafan.toml"
    assert "use_dedup = false" in config.read_text("utf-8")
    config.write_text(
        config.read_text("utf-8").replace("use_dedup = false", "use_dedup = true"), "utf-8"
    )
    merged = CliRunner().invoke(app, ["publish", str(export), *to_dir])
    assert merged.exit_code == 0, merged.output
    assert "dedup: 13 merged cards in place of 27" in merged.output
    assert "documents: 5 from 74 cards" in merged.output
    assert "dedup (experimental), used by publish" in (
        CliRunner().invoke(app, ["stats", str(export)]).output
    )
