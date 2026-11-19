"""An in-memory open-notebook behind respx, answering like the live v1.15.1 API.

Response bodies follow the shapes recorded in `docs/open-notebook-api.md`;
all ids and texts are invented.
"""

import itertools
import json
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx
import respx

URL = "http://open-notebook.test"


@dataclass
class FakeSource:
    id: str
    title: str
    content: str
    notebooks: list[str]
    processing: list[str]  # statuses still to report; the last one sticks
    chunks: int = 0
    reported: str = "new"  # the last status reported; embedding needs "completed"


@dataclass
class FakeJob:
    source_id: str
    statuses: list[str]  # still to report; the last one sticks
    success: bool = True
    error: str = ""


@dataclass
class FakeOpenNotebook:
    embedding_model: str | None = "model:embed"
    chat_model: str | None = "model:chat"
    notebooks: dict[str, str] = field(default_factory=dict)  # id -> name
    sources: dict[str, FakeSource] = field(default_factory=dict)
    jobs: dict[str, FakeJob] = field(default_factory=dict)
    # What the next sources and jobs report while they run.
    processing: list[str] = field(default_factory=lambda: ["queued", "completed"])
    job_statuses: list[str] = field(default_factory=lambda: ["running", "completed"])
    job_success: bool = True
    deleted: list[str] = field(default_factory=list)
    # Creates that store the source and then break off without an answer.
    lost_creates: int = 0
    # Creates that fail with 500 before storing anything.
    failed_creates: int = 0
    # Answers to job status requests before the real one: a status code, or
    # "timeout" for a request that times out.
    job_errors: list[int | str] = field(default_factory=list)
    forget_jobs: bool = False  # jobs vanish from the job store once started
    calls: list[str] = field(default_factory=list)
    _ids: Iterator[int] = field(default_factory=lambda: itertools.count(1))

    def new_id(self, table: str) -> str:
        return f"{table}:fake{next(self._ids):04d}"

    def add_notebook(self, name: str) -> str:
        notebook_id = self.new_id("notebook")
        self.notebooks[notebook_id] = name
        return notebook_id

    def add_source(
        self, notebook_id: str, title: str = "Someone else's source", content: str = "text"
    ) -> str:
        source = FakeSource(
            self.new_id("source"), title, content, [notebook_id], ["completed"], 3, "completed"
        )
        self.sources[source.id] = source
        return source.id

    def in_notebook(self, notebook_id: str) -> list[FakeSource]:
        return [s for s in self.sources.values() if notebook_id in s.notebooks]

    # Routes

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/api")
        self.calls.append(f"{request.method} {path}")
        for method, pattern, handler in self._routes():
            match = re.fullmatch(pattern, path)
            if request.method == method and match:
                return handler(request, *match.groups())
        return httpx.Response(404, json={"detail": "Not Found"})

    def _routes(self) -> list[tuple[str, str, Callable[..., httpx.Response]]]:
        return [
            ("GET", "/models/defaults", self._defaults),
            ("GET", "/notebooks", self._list_notebooks),
            ("POST", "/notebooks", self._create_notebook),
            ("DELETE", r"/notebooks/([^/]+)", self._delete_notebook),
            ("POST", "/sources/json", self._create_source),
            ("GET", "/sources", self._list_sources),
            ("GET", r"/sources/([^/]+)/status", self._status),
            ("GET", r"/sources/([^/]+)", self._get_source),
            ("DELETE", r"/sources/([^/]+)", self._delete_source),
            ("POST", "/embed", self._embed),
            ("GET", r"/commands/jobs/([^/]+)", self._job),
            ("POST", "/search", self._search),
        ]

    def _defaults(self, request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "default_chat_model": self.chat_model,
                "default_transformation_model": None,
                "large_context_model": None,
                "default_text_to_speech_model": None,
                "default_speech_to_text_model": None,
                "default_embedding_model": self.embedding_model,
                "default_tools_model": None,
            },
        )

    def _notebook_json(self, notebook_id: str) -> dict[str, Any]:
        return {
            "id": notebook_id,
            "name": self.notebooks[notebook_id],
            "description": "",
            "archived": False,
            "created": "2026-01-01 10:00:00.000000+00:00",
            "updated": "2026-01-01 10:00:00.000000+00:00",
            "source_count": len(self.in_notebook(notebook_id)),
            "note_count": 0,
        }

    def _list_notebooks(self, request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=[self._notebook_json(i) for i in self.notebooks])

    def _create_notebook(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        return httpx.Response(200, json=self._notebook_json(self.add_notebook(body["name"])))

    def _delete_notebook(self, request: httpx.Request, notebook_id: str) -> httpx.Response:
        if self.notebooks.pop(notebook_id, None) is None:
            return httpx.Response(404, json={"detail": "Notebook not found"})
        assert "delete_exclusive_sources" not in request.url.params  # sources only unlinked
        for source in self.sources.values():
            if notebook_id in source.notebooks:
                source.notebooks.remove(notebook_id)
        return httpx.Response(
            200, json={"message": "Notebook deleted successfully", "deleted_sources": 0}
        )

    def _list_sources(self, request: httpx.Request) -> httpx.Response:
        params = request.url.params
        limit, offset = int(params["limit"]), int(params["offset"])
        assert limit <= 100  # the server's maximum
        assert (params["sort_by"], params["sort_order"]) == ("created", "asc")  # stable pages
        found = self.in_notebook(params["notebook_id"])[offset : offset + limit]
        return httpx.Response(200, json=[{"id": s.id, "title": s.title} for s in found])

    def _create_source(self, request: httpx.Request) -> httpx.Response:
        if self.failed_creates:
            self.failed_creates -= 1
            return httpx.Response(500, json={"detail": "Error creating source"})
        body = json.loads(request.content)
        assert body["type"] == "text"
        assert body["embed"] is False
        assert body["async_processing"] is True
        for notebook_id in body["notebooks"]:
            if notebook_id not in self.notebooks:
                return httpx.Response(404, json={"detail": f"Notebook {notebook_id} not found"})
        source = FakeSource(
            self.new_id("source"),
            body["title"],
            body["content"],
            list(body["notebooks"]),
            list(self.processing),
        )
        self.sources[source.id] = source
        if self.lost_creates:
            self.lost_creates -= 1
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(
            200,
            json={
                "id": source.id,
                "title": source.title,
                "topics": [],
                "asset": None,
                "full_text": None,
                "embedded": False,
                "embedded_chunks": 0,
                "file_available": None,
                "created": "2026-01-01 10:00:00.000000+00:00",
                "updated": "2026-01-01 10:00:00.000000+00:00",
                "command_id": self.new_id("command"),
                "status": "new",
                "processing_info": {"async": True, "queued": True},
                "notebooks": None,
            },
        )

    @staticmethod
    def _next(statuses: list[str]) -> str:
        return statuses.pop(0) if len(statuses) > 1 else statuses[0]

    def _status(self, request: httpx.Request, source_id: str) -> httpx.Response:
        source = self.sources.get(source_id)
        if source is None:
            return httpx.Response(404, json={"detail": "Source not found"})
        status = source.reported = self._next(source.processing)
        return httpx.Response(
            200,
            json={
                "status": status,
                "message": f"Source processing {status}",
                "processing_info": {"status": status},
                "command_id": "command:processing",
            },
        )

    def _get_source(self, request: httpx.Request, source_id: str) -> httpx.Response:
        source = self.sources.get(source_id)
        if source is None:
            return httpx.Response(404, json={"detail": "Source not found"})
        return httpx.Response(
            200,
            json={
                "id": source.id,
                "title": source.title,
                "full_text": source.content,
                "embedded": source.chunks > 0,
                "embedded_chunks": source.chunks,
                "notebooks": source.notebooks,
            },
        )

    def _delete_source(self, request: httpx.Request, source_id: str) -> httpx.Response:
        if self.sources.pop(source_id, None) is None:
            return httpx.Response(404, json={"detail": "Source not found"})
        self.deleted.append(source_id)
        return httpx.Response(200, json={"message": "Source deleted successfully"})

    def _embed(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        source = self.sources.get(body["item_id"])
        if source is None:
            return httpx.Response(404, json={"detail": "source not found"})
        if source.reported != "completed":
            return httpx.Response(
                500,
                json={
                    "detail": f"Error embedding content: Source {source.id} has no text to "
                    "vectorize"
                },
            )
        command_id = self.new_id("command")
        if not self.forget_jobs:
            self.jobs[command_id] = FakeJob(source.id, list(self.job_statuses), self.job_success)
        return httpx.Response(
            200,
            json={
                "success": True,
                "message": "Source embedding job submitted",
                "item_id": source.id,
                "item_type": "source",
                "command_id": command_id,
            },
        )

    def _job(self, request: httpx.Request, command_id: str) -> httpx.Response:
        if self.job_errors:
            error = self.job_errors.pop(0)
            if error == "timeout":
                raise httpx.ReadTimeout("timed out", request=request)
            return httpx.Response(int(error), json={"detail": "Service unavailable"})
        job = self.jobs.get(command_id)
        if job is None:
            return httpx.Response(500, json={"detail": "Failed to fetch job status"})
        status = self._next(job.statuses)
        result: dict[str, Any] | None = None
        if status == "completed":
            content = self.sources[job.source_id].content
            chunks = sum(c.startswith("## ") for c in chunks_of(content)) if job.success else 0
            if job.success and job.source_id in self.sources:
                self.sources[job.source_id].chunks = max(chunks, 1)
            result = {
                "success": job.success,
                "source_id": job.source_id,
                "chunks_created": max(chunks, 1) if job.success else 0,
                "error_message": None if job.success else "Embedding count mismatch",
            }
        return httpx.Response(
            200,
            json={
                "job_id": command_id,
                "status": status,
                "result": result,
                "error_message": "",
                "created": None,
                "updated": None,
                "progress": None,
            },
        )

    def _search(self, request: httpx.Request) -> httpx.Response:
        """Vector search, with the share of query words in a chunk as its similarity.

        Like the real one: the `limit` nearest chunks are taken first, then
        grouped by source, best source first.
        """
        body = json.loads(request.content)
        assert body["type"] == "vector"
        assert (body["search_sources"], body["search_notes"]) == (True, False)
        words = set(body["query"].lower().split())
        chunks = [
            (len(words & set(chunk.lower().split())) / len(words), source, chunk)
            for notebook_id in body["notebook_ids"]
            for source in self.in_notebook(notebook_id)
            if source.chunks
            for chunk in chunks_of(source.content)
        ]
        chunks.sort(key=lambda item: -item[0])  # stable: ties keep document order
        groups: dict[str, list[tuple[float, FakeSource, str]]] = {}
        for item in chunks[: body["limit"]]:
            if item[0] >= body["minimum_score"]:
                groups.setdefault(item[1].id, []).append(item)
        results = [
            {
                "id": source_id,
                "parent_id": source_id,
                "title": group[0][1].title,
                "similarity": group[0][0],
                "matches": [chunk for _, _, chunk in group],
            }
            for source_id, group in groups.items()
        ]
        return httpx.Response(
            200, json={"results": results, "total_count": len(results), "search_type": "vector"}
        )


def chunks_of(content: str) -> list[str]:
    """A document cut at its `##` headings, as open-notebook chunks a sarafan document."""
    return [part.strip() for part in re.split(r"\n(?=## )", content) if part.strip()]


@contextmanager
def serve(fake: FakeOpenNotebook) -> Iterator[FakeOpenNotebook]:
    with respx.mock(base_url=URL, assert_all_called=False) as router:
        router.route().mock(side_effect=fake.handle)
        yield fake
