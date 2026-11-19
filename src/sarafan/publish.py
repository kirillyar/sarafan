"""Publishing documents: to open-notebook, or to files on disk.

Both publishers take the full current set of documents of one chat and make
the target match it: new and changed documents are written, unchanged ones
are left alone, and documents that no longer exist are removed. Removal only
ever touches what sarafan wrote itself: sources whose ids are stored in the
chat's state, or files listed in the publisher's own manifest.

A `Selection` publishes part of it: documents whose title contains a text,
and at most so many changed documents, smallest first. Everything outside
the selection stays exactly as it is, and documents that no longer exist
are removed only by a run after which every current document is published,
so a renamed topic never disappears before its new document is there.
"""

import datetime as dt
import json
import re
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from sarafan.config import DEFAULT_EMBED_TIMEOUT
from sarafan.documents import Document
from sarafan.errors import SarafanError
from sarafan.models import PublishedSource
from sarafan.opennotebook import Job, Notebook, OpenNotebookClient, OpenNotebookError
from sarafan.storage import Store

DEFAULT_TIMEOUT = DEFAULT_EMBED_TIMEOUT
POLL_SECONDS = 2.0
MANIFEST_FILE = ".sarafan-documents-{chat_id}.json"  # one per chat
CHECK_DOCUMENT = """# Sarafan check

## Which engine oil do owners use in winter?
*Sarafan check · Engine*

Most owners reported 0W-30 in winter; two confirmed it.
"""

_UNSAFE_FILE_CHARS = re.compile(r'[\x00-\x1f/\\:*?"<>|]')
_JOB_FAILED = frozenset({"failed", "canceled", "cancelled"})
_JOB_OVER = _JOB_FAILED | {"completed"}


@dataclass
class PublishReport:
    created: list[str] = field(default_factory=list)  # titles of new documents
    replaced: list[str] = field(default_factory=list)  # titles of changed documents
    unchanged: list[str] = field(default_factory=list)
    removed: int = 0  # documents that no longer exist, removed
    # Documents that no longer exist and were removed: file names, or the
    # topic part of their titles in open-notebook.
    removed_documents: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    # Selected changed documents not published by this run (limit, or a stop).
    left: list[str] = field(default_factory=list)
    outside: int = 0  # documents outside the selection, left as they are
    outside_changed: int = 0  # of them, documents that still need uploading
    # Sources earlier runs left pending: deleted, or taken as live because
    # they turned out fully embedded with the current text.
    cleaned: int = 0
    adopted: int = 0
    # Documents whose upload of an earlier run is still being embedded: not
    # uploaded again (they are in `left` when they changed).
    waiting: list[str] = field(default_factory=list)
    # Documents that no longer exist, kept while some current one is not published.
    held: list[str] = field(default_factory=list)
    stopped: str = ""  # why this run stopped uploading (embedding failed or stalled)

    @property
    def complete(self) -> bool:
        """Every current document is up: only then may vanished ones be removed.

        A renamed topic's old document stays until its new one is published,
        whether the new one was left by a limit or is outside `--only`.
        """
        return not self.left and not self.outside_changed


@dataclass(frozen=True)
class Selection:
    """Which documents a run publishes; the default is all of them."""

    only: str | None = None  # a text the title contains, case-insensitive
    limit: int | None = None  # changed documents at most, smallest first

    def matches(self, title: str) -> bool:
        return self.only is None or self.only.casefold() in title.casefold()

    def allows(self, published: int) -> bool:
        """Whether one more changed document may be published after `published`."""
        return self.limit is None or published < self.limit


def publishing_order(document: Document) -> tuple[int, str]:
    """Smallest first, so a first try is quick; then by title."""
    return len(document.upload.encode("utf-8")), document.title


class Publisher(Protocol):
    def publish(
        self, documents: Sequence[Document], selection: Selection = Selection()
    ) -> PublishReport: ...


# Files


class FilePublisher:
    """Documents as `<title>.md` files in one directory.

    Each chat keeps its own manifest in the directory, listing the files it
    wrote and their content hashes, so several chats can share a directory.
    A later run rewrites only changed documents and deletes only files its
    own manifest lists; it never overwrites a file it did not write.
    """

    def __init__(self, directory: Path, chat_id: int) -> None:
        self.directory = directory
        self.chat_id = chat_id

    @property
    def manifest_path(self) -> Path:
        return self.directory / MANIFEST_FILE.format(chat_id=self.chat_id)

    def publish(
        self, documents: Sequence[Document], selection: Selection = Selection()
    ) -> PublishReport:
        report = PublishReport()
        manifest_path = self.manifest_path
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            written = self._manifest(manifest_path)
            names = _file_names(documents)
            selected = [d for d in documents if selection.matches(d.title)]
            report.outside = len(documents) - len(selected)
            report.outside_changed = sum(
                written.get(names[d.key]) != d.content_hash
                for d in documents
                if not selection.matches(d.title)
            )
            foreign = sorted(
                names[d.key]
                for d in selected
                if names[d.key] not in written and (self.directory / names[d.key]).exists()
            )
            if foreign:
                raise SarafanError(
                    f"{self.directory} already has files sarafan did not write for this chat: "
                    f"{', '.join(foreign)}; move them or choose another folder"
                )
            manifest = dict(written)
            changed: list[Document] = []
            for document in selected:
                name = names[document.key]
                if written.get(name) == document.content_hash and (self.directory / name).exists():
                    report.unchanged.append(document.title)
                else:
                    changed.append(document)
            for document in sorted(changed, key=publishing_order):
                if not selection.allows(len(report.created) + len(report.replaced)):
                    report.left.append(document.title)
                    continue
                name = names[document.key]
                (report.replaced if name in written else report.created).append(document.title)
                (self.directory / name).write_text(document.content, encoding="utf-8")
                manifest[name] = document.content_hash
            for name in sorted(set(written) - set(names.values())):
                title = name.removesuffix(".md")
                if not report.complete or not selection.matches(title):
                    report.held.append(title)
                    continue
                (self.directory / name).unlink(missing_ok=True)
                del manifest[name]
                report.removed += 1
                report.removed_documents.append(title)
            manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        except OSError as exc:
            raise SarafanError(f"cannot write documents to {self.directory}: {exc}") from exc
        return report

    @staticmethod
    def _manifest(path: Path) -> dict[str, str]:
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text("utf-8"))
        except ValueError as exc:
            raise SarafanError(f"{path} is not a sarafan manifest") from exc
        if not isinstance(data, dict):
            raise SarafanError(f"{path} is not a sarafan manifest")
        # Only plain file names in this directory, whatever the file says.
        return {
            str(k): str(v)
            for k, v in data.items()
            if Path(str(k)).name == k and str(k).endswith(".md")
        }


def _file_names(documents: Sequence[Document]) -> dict[str, str]:
    names: dict[str, str] = {}
    seen: set[str] = set()
    for document in documents:
        name = _UNSAFE_FILE_CHARS.sub("_", document.title).strip(" .") + ".md"
        if name.casefold() in seen:
            raise SarafanError(f"two documents would be written to the same file {name!r}")
        seen.add(name.casefold())
        names[document.key] = name
    return names


# open-notebook


def preflight(client: OpenNotebookClient) -> list[str]:
    """Stop if open-notebook is unreachable or cannot embed; warnings otherwise."""
    defaults = client.model_defaults()
    if defaults.embedding is None:
        raise SarafanError(
            f"open-notebook at {client.url} has no default embedding model; "
            "set one in its Models settings"
        )
    if defaults.chat is None:
        return ["open-notebook has no default chat model: search works, chat and ask do not"]
    return []


def find_notebook(client: OpenNotebookClient, name: str) -> Notebook | None:
    """The one notebook with this name, None if there is none; several are an error."""
    found = [n for n in client.notebooks() if n.name == name]
    if len(found) > 1:
        ids = ", ".join(n.id for n in found)
        raise SarafanError(
            f"{len(found)} open-notebook notebooks are named {name!r} ({ids}); "
            "rename all but one, or set another notebook name in sarafan.toml"
        )
    return found[0] if found else None


class OpenNotebookPublisher:
    """Documents as text sources in one open-notebook notebook.

    A changed document gets a new source; the old one is deleted only after
    the new one is embedded. Every created source is stored (as pending)
    before it is waited for, so an interrupted run leaves nothing that a
    later run cannot find and delete. Sources not created by sarafan are
    never touched.
    """

    def __init__(  # noqa: PLR0913 - the target, and how to wait and timestamp
        self,
        client: OpenNotebookClient,
        store: Store,
        *,
        notebook: str,
        description: str = "",
        waiter: Waiter | None = None,
        now: Callable[[], dt.datetime] = lambda: dt.datetime.now(dt.UTC),
    ) -> None:
        self.client = client
        self.store = store
        self.notebook_name = notebook
        self.description = description
        self.waiter = waiter or Waiter()
        self.now = now

    def notebook(self) -> Notebook:
        """The notebook with the configured name, created if missing."""
        found = find_notebook(self.client, self.notebook_name)
        if found is not None:
            return found
        return self.client.create_notebook(self.notebook_name, self.description)

    def publish(
        self, documents: Sequence[Document], selection: Selection = Selection()
    ) -> PublishReport:
        """Publish the selected documents.

        An embedding that fails or stalls (a provider quota or rate limit
        looks like either) stops the run: no further document is started,
        published ones stay, and the unfinished source is handled as an
        interrupted run's. The report says why and what is left.
        """
        report = PublishReport(warnings=preflight(self.client))
        notebook = self.notebook()
        prefix = documents[0].title.removesuffix(documents[0].key) if documents else ""
        self._settle_pending(documents, selection, prefix, notebook, report)
        live: dict[str, list[PublishedSource]] = {}
        for source in self.store.load_sources():
            if source.state == "live":
                live.setdefault(source.document_key, []).append(source)
        changed = self._keep_unchanged(documents, selection, live, notebook, report)
        for document, existing in sorted(changed, key=lambda pair: publishing_order(pair[0])):
            published = len(report.created) + len(report.replaced)
            if report.stopped or document.key in report.waiting or not selection.allows(published):
                report.left.append(document.title)
                continue
            try:
                self._create(document, notebook)
            except (EmbeddingFailed, WaitTimeout) as exc:
                report.stopped = str(exc)
                report.left.append(document.title)
                continue
            (report.replaced if existing else report.created).append(document.title)
            for source in existing:
                self._remove(source)
        # What is left in `live` belongs to documents that no longer exist.
        for key, sources in live.items():
            if not report.complete or not selection.matches(prefix + key):
                report.held.append(key)
                continue
            for source in sources:
                self._remove(source)
            report.removed += 1
            report.removed_documents.append(key)
        return report

    def _keep_unchanged(
        self,
        documents: Sequence[Document],
        selection: Selection,
        live: dict[str, list[PublishedSource]],
        notebook: Notebook,
        report: PublishReport,
    ) -> list[tuple[Document, list[PublishedSource]]]:
        """The selected documents that need uploading, with their current sources.

        Takes every document's sources out of `live`; unchanged selected
        documents are reported and lose any extra source.
        """
        changed = []
        for document in documents:
            existing = live.pop(document.key, [])
            if not selection.matches(document.title):
                report.outside += 1
                # By the stored hash only: no request for documents left alone.
                if not any(
                    s.content_hash == document.content_hash and s.notebook_id == notebook.id
                    for s in existing
                ):
                    report.outside_changed += 1
                continue
            kept = next((s for s in existing if self._is_current(s, document, notebook)), None)
            if kept is None:
                changed.append((document, existing))
                continue
            report.unchanged.append(document.title)
            for source in existing:
                if source is not kept:
                    self._remove(source)
        return changed

    def _is_current(self, source: PublishedSource, document: Document, notebook: Notebook) -> bool:
        return (
            source.content_hash == document.content_hash
            and source.notebook_id == notebook.id
            and self.client.embedded_chunks(source.source_id) not in {None, 0}
        )

    def _settle_pending(
        self,
        documents: Sequence[Document],
        selection: Selection,
        prefix: str,
        notebook: Notebook,
        report: PublishReport,
    ) -> None:
        """Finish with sources an earlier run left pending, once nothing works on them.

        A source whose embedding job is still running is kept: deleting it
        then would leave the job's chunks in search without a source. One
        that was fully embedded with the current text (a run that stopped
        waiting too early) becomes the document's source instead of being
        uploaded and embedded again; any other is deleted. Pending sources
        of documents outside the selection are left alone.
        """
        current = {d.key: d.content_hash for d in documents}
        for source in self.store.load_sources():
            if source.state != "pending" or not selection.matches(prefix + source.document_key):
                continue
            busy, job = self._embedding_busy(source)
            fresh = (
                current.get(source.document_key) == source.content_hash
                and source.notebook_id == notebook.id
            )
            if busy:
                report.warnings.append(
                    f"source {source.source_id} of {source.document_key!r} from an interrupted "
                    f"run may still be being embedded ({busy}); it stays pending until a later "
                    "run finds that over"
                )
                if fresh:  # it may still become the document's source: no second upload
                    report.waiting.append(source.document_key)
            elif fresh and self._embedded(source, job):
                self.store.save_source(source.model_copy(update={"state": "live"}))
                report.adopted += 1
            else:
                self._remove(source)
                report.cleaned += 1

    def _embedded(self, source: PublishedSource, job: Job | None) -> bool:
        """Whether the source's finished embedding job (`job`, None if open-notebook
        forgot it) left chunks, without reporting a failure."""
        if not source.embed_command:
            return False
        if job is not None and (job.status != "completed" or job.success is not True):
            return False
        return bool(self.client.embedded_chunks(source.source_id))

    def _embedding_busy(self, source: PublishedSource) -> tuple[str, Job | None]:
        """Why the source's embedding job may still write chunks ("" if it cannot), and the job."""
        if not source.embed_command:
            return "", None  # embedding never started
        try:
            job = self.client.job(source.embed_command)
        except OpenNotebookError as exc:
            # A timeout or a restart says nothing about the job.
            return f"job status unavailable: {exc}", None
        if job is not None:
            return ("" if job.status in _JOB_OVER else f"job {job.status}"), job
        # open-notebook no longer knows the job. Its chunks are written in one
        # bulk insert, so chunks on the source mean the job finished; a source
        # already gone has nothing left to delete.
        chunks = self.client.embedded_chunks(source.source_id)
        if chunks is None or chunks > 0:
            return "", None
        return "open-notebook no longer knows its job, and it has no chunks yet", None

    def _remove(self, source: PublishedSource) -> None:
        """Delete a source sarafan stored, then forget it (also if it was already gone)."""
        self.client.delete_source(source.source_id)
        self.store.forget_source(source.source_id)

    def _find_created(self, notebook: Notebook, document: Document) -> str | None:
        """The source a broken-off create stored, if it can be told apart for sure.

        It must have the document's title, be unrecorded by sarafan, and hold
        exactly the text this run uploaded; a source of the owner's with the
        same title is never taken.
        """
        known = {s.source_id for s in self.store.load_sources()}
        candidates = [
            i for i, t in self.client.sources(notebook.id) if t == document.title and i not in known
        ]
        found = [i for i in candidates if self._holds(i, document)]
        if len(found) > 1:
            raise SarafanError(
                f"creating {document.title!r} failed, and the notebook has {len(found)} "
                f"unrecorded sources with its title and text ({', '.join(found)}); "
                "delete them by hand"
            )
        return found[0] if found else None

    def _holds(self, source_id: str, document: Document) -> bool:
        try:
            self.waiter.until_processed(self.client, source_id, document.title)
        except EmbeddingFailed, WaitTimeout:
            return False
        return self.client.full_text(source_id) == document.upload

    def _create(self, document: Document, notebook: Notebook) -> None:
        try:
            source_id = self.client.create_source(notebook.id, document.title, document.upload)
        except OpenNotebookError:
            # The server may have stored the source before the call broke off.
            found = self._find_created(notebook, document)
            if found is None:
                raise
            source_id = found
        source = PublishedSource(
            chat_id=self.store.chat_id,
            source_id=source_id,
            document_key=document.key,
            notebook_id=notebook.id,
            content_hash=document.content_hash,
            state="pending",
            published_at=self.now(),
        )
        self.store.save_source(source)

        def started(command: str) -> None:
            nonlocal source
            source = source.model_copy(update={"embed_command": command})
            self.store.save_source(source)

        try:
            self.waiter.until_embedded(self.client, source_id, document.title, started)
        except EmbeddingFailed:
            # The jobs on this source are over, so it can go without leaving chunks.
            self._remove(source)
            raise
        except WaitTimeout as exc:
            raise WaitTimeout(
                f"{exc}; the source stays recorded, and once open-notebook is done with it "
                "a later run keeps it if it is fully embedded, or deletes it",
                exc.embedding,
            ) from exc
        self.store.save_source(source.model_copy(update={"state": "live"}))


class EmbeddingFailed(SarafanError):
    """open-notebook finished with a source and reported a failure."""


class WaitTimeout(SarafanError):
    """open-notebook was still busy with a source when the time was up.

    `embedding` is the command id of the embedding job if it had started:
    that job may still write chunks.
    """

    def __init__(self, message: str, embedding: str | None) -> None:
        super().__init__(message)
        self.embedding = embedding


@dataclass(frozen=True)
class Waiter:
    """Polls open-notebook until a new source is processed and embedded."""

    timeout: float = DEFAULT_TIMEOUT
    sleep: Callable[[float], None] = time.sleep
    clock: Callable[[], float] = time.monotonic

    def until_processed(self, client: OpenNotebookClient, source_id: str, title: str) -> float:
        """Wait until open-notebook has stored the source's text; the deadline used."""
        deadline = self.clock() + self.timeout
        while True:
            status = client.processing_status(source_id)
            if status == "completed":
                return deadline
            if status is None or status == "failed":
                raise EmbeddingFailed(
                    f"open-notebook could not process {title!r} (status {status})"
                )
            self._pause(deadline, f"processing of {title!r}", None)

    def until_embedded(
        self,
        client: OpenNotebookClient,
        source_id: str,
        title: str,
        started: Callable[[str], None] | None = None,
    ) -> int:
        """Wait for processing, start embedding, wait for it; the embedded chunks.

        `started` hears the command id of the embedding job as soon as it exists.
        """
        deadline = self.until_processed(client, source_id, title)
        command = client.embed_source(source_id)
        if started is not None:
            started(command)
        while True:
            job = client.job(command)
            if job is None:  # not EmbeddingFailed: the job may still write chunks
                raise SarafanError(
                    f"open-notebook does not know the embedding job {command} of {title!r}"
                )
            if job.status == "completed":
                if not job.success or job.chunks == 0:
                    raise EmbeddingFailed(f"embedding {title!r} failed: {job.error or 'no chunks'}")
                break
            if job.status in _JOB_FAILED:
                raise EmbeddingFailed(f"embedding {title!r} failed: {job.error or job.status}")
            self._pause(deadline, f"embedding of {title!r}", command)
        chunks = client.embedded_chunks(source_id)
        if not chunks:
            raise EmbeddingFailed(f"open-notebook reports no embedded chunks for {title!r}")
        return chunks

    def _pause(self, deadline: float, what: str, embedding: str | None) -> None:
        if self.clock() >= deadline:
            raise WaitTimeout(
                f"gave up waiting for the {what} after {self.timeout:.0f} s", embedding
            )
        self.sleep(POLL_SECONDS)


@dataclass(frozen=True)
class NotebookCheck:
    notebook: str
    chunks: int
    seconds: float
    warnings: list[str]


def run_notebook_check(client: OpenNotebookClient, waiter: Waiter) -> NotebookCheck:
    """Publish one invented document into a new notebook, then delete both.

    The live check of the whole flow (preflight, upload, processing,
    embedding); it touches nothing but the notebook and source it creates.
    """
    warnings = preflight(client)
    name = f"sarafan-check-{uuid.uuid4().hex[:8]}"
    started = waiter.clock()
    notebook = client.create_notebook(name, "Temporary notebook of `sarafan notebook-check`.")
    leave = False  # an embedding job may still write chunks for the source
    try:
        source_id = client.create_source(notebook.id, f"{name} — Engine", CHECK_DOCUMENT)
        try:
            chunks = waiter.until_embedded(client, source_id, f"{name} — Engine")
        except WaitTimeout as exc:
            if exc.embedding is None:
                raise
            leave = True
            raise SarafanError(
                f"{exc}; its job may still write chunks, so the notebook {name!r} and its "
                "source are left in place: delete the notebook in open-notebook later"
            ) from exc
        finally:
            if not leave:
                client.delete_source(source_id)
    finally:
        if not leave:
            client.delete_notebook(notebook.id)
    return NotebookCheck(name, chunks, waiter.clock() - started, warnings)
