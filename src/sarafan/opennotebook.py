"""A thin client for the parts of the open-notebook REST API that publishing uses.

Facts about the API are in `docs/open-notebook-api.md`. The client only
translates calls and errors; what to create and delete is decided by
`sarafan.publish`.
"""

from dataclasses import dataclass
from typing import Any, Self

import httpx

from sarafan.errors import SarafanError

DEFAULT_URL = "http://localhost:5055"
REQUEST_TIMEOUT = 60.0
PAGE_SIZE = 100  # the most GET /api/sources returns at once


class OpenNotebookError(SarafanError):
    """open-notebook is unreachable or answered with an error.

    `status` and `detail` are set when it answered (None when unreachable).
    """

    def __init__(self, message: str, status: int | None = None, detail: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.detail = detail


# What GET /api/commands/jobs/{id} answers for a job id it does not know
# (docs/open-notebook-api.md); other errors there mean nothing about the job.
UNKNOWN_JOB = (500, "Failed to fetch job status")


@dataclass(frozen=True)
class ModelDefaults:
    chat: str | None
    embedding: str | None


@dataclass(frozen=True)
class Notebook:
    id: str
    name: str


@dataclass(frozen=True)
class Job:
    """An open-notebook command (here: embedding one source)."""

    status: str  # new, queued, running, completed, failed, canceled, unknown
    success: bool | None  # what the command reported, once completed
    chunks: int
    error: str


@dataclass(frozen=True)
class SearchHit:
    source_id: str
    title: str
    text: str  # the chunk (or insight), as stored
    chunk: bool  # a chunk of the source, not an insight about it


class OpenNotebookClient:
    def __init__(
        self,
        url: str = DEFAULT_URL,
        *,
        password: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.url = url.rstrip("/")
        headers = {"Authorization": f"Bearer {password}"} if password else {}
        self._http = httpx.Client(
            base_url=f"{self.url}/api",
            headers=headers,
            timeout=REQUEST_TIMEOUT,
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _call(self, method: str, path: str, *, missing_ok: bool = False, **kwargs: Any) -> Any:
        """The JSON answer, or None for a 404 when `missing_ok`."""
        try:
            try:
                response = self._http.request(method, path, **kwargs)
            except httpx.TransportError:
                if method != "GET":
                    raise  # the server may already have applied a write
                response = self._http.request(method, path, **kwargs)
        except httpx.TransportError as exc:
            raise OpenNotebookError(f"cannot reach open-notebook at {self.url}: {exc}") from exc
        if response.status_code == httpx.codes.NOT_FOUND and missing_ok:
            return None
        if response.status_code == httpx.codes.UNAUTHORIZED:
            raise OpenNotebookError(
                f"open-notebook at {self.url} asks for a password: set OPEN_NOTEBOOK_PASSWORD"
            )
        if response.is_error:
            detail = _detail(response)
            raise OpenNotebookError(
                f"open-notebook: {method} {path} failed with {response.status_code}: {detail}",
                status=response.status_code,
                detail=detail,
            )
        try:
            return response.json()
        except ValueError as exc:
            raise OpenNotebookError(f"open-notebook: {method} {path} returned no JSON") from exc

    # Models

    def model_defaults(self) -> ModelDefaults:
        data = self._call("GET", "/models/defaults")
        return ModelDefaults(
            chat=data.get("default_chat_model"), embedding=data.get("default_embedding_model")
        )

    # Notebooks

    def notebooks(self) -> list[Notebook]:
        """All notebooks, archived ones included."""
        return [Notebook(n["id"], n["name"]) for n in self._call("GET", "/notebooks")]

    def create_notebook(self, name: str, description: str) -> Notebook:
        data = self._call("POST", "/notebooks", json={"name": name, "description": description})
        return Notebook(data["id"], data["name"])

    def delete_notebook(self, notebook_id: str) -> None:
        """Delete a notebook; its sources are only unlinked, never deleted."""
        self._call("DELETE", f"/notebooks/{notebook_id}")

    # Sources

    def create_source(self, notebook_id: str, title: str, content: str) -> str:
        """Create a text source without embedding it; returns its id at once."""
        data = self._call(
            "POST",
            "/sources/json",
            json={
                "type": "text",
                "notebooks": [notebook_id],
                "title": title,
                "content": content,
                "embed": False,
                "async_processing": True,
            },
        )
        return str(data["id"])

    def sources(self, notebook_id: str) -> list[tuple[str, str]]:
        """(id, title) of every source in a notebook, page by page."""
        # Oldest first, so sources other chats add meanwhile land on later
        # pages instead of shifting the rows already read; ids are deduplicated
        # in case an update still moves a row.
        found: dict[str, str] = {}
        offset = 0
        while True:
            page = self._call(
                "GET",
                "/sources",
                params={
                    "notebook_id": notebook_id,
                    "limit": PAGE_SIZE,
                    "offset": offset,
                    "sort_by": "created",
                    "sort_order": "asc",
                },
            )
            offset += len(page)
            for item in page:
                found.setdefault(str(item["id"]), str(item.get("title") or ""))
            if len(page) < PAGE_SIZE:
                return list(found.items())

    def processing_status(self, source_id: str) -> str | None:
        """queued, running, completed, failed, unknown; None if the source is gone."""
        data = self._call("GET", f"/sources/{source_id}/status", missing_ok=True)
        if data is None:
            return None
        return str(data.get("status") or "unknown")

    def embed_source(self, source_id: str) -> str:
        """Start embedding a processed source; returns the command id of the job."""
        data = self._call("POST", "/embed", json={"item_id": source_id, "item_type": "source"})
        command = data.get("command_id")
        if not command:
            raise OpenNotebookError(f"open-notebook started no embedding job for {source_id}")
        return str(command)

    def job(self, command_id: str) -> Job | None:
        """The job's state; None when open-notebook answers that it does not know it."""
        try:
            data = self._call("GET", f"/commands/jobs/{command_id}")
        except OpenNotebookError as exc:
            if (exc.status, exc.detail) == UNKNOWN_JOB:
                return None
            raise
        result = data.get("result") or {}
        success = result.get("success")
        return Job(
            status=str(data.get("status") or "unknown"),
            success=success if isinstance(success, bool) else None,
            chunks=int(result.get("chunks_created") or 0),
            error=str(result.get("error_message") or data.get("error_message") or ""),
        )

    def full_text(self, source_id: str) -> str | None:
        """The stored text (byte-identical to the upload); None if missing or unprocessed."""
        data = self._call("GET", f"/sources/{source_id}", missing_ok=True)
        if data is None or data.get("full_text") is None:
            return None
        return str(data["full_text"])

    def embedded_chunks(self, source_id: str) -> int | None:
        """Chunks with embeddings; None if the source does not exist."""
        data = self._call("GET", f"/sources/{source_id}", missing_ok=True)
        if data is None:
            return None
        return int(data.get("embedded_chunks") or 0)

    def delete_source(self, source_id: str) -> bool:
        """Delete a source with its embeddings; False if it was already gone."""
        return self._call("DELETE", f"/sources/{source_id}", missing_ok=True) is not None

    # Search

    def vector_search(self, query: str, notebook_id: str, limit: int) -> list[SearchHit]:
        """The `limit` chunks of a notebook nearest to the query, as open-notebook returns them.

        open-notebook takes the nearest chunks first and then groups them by
        source, best source first, so the order of the hits is only exact
        between sources; within a source it is not guaranteed.
        """
        data = self._call(
            "POST",
            "/search",
            json={
                "query": query,
                "type": "vector",
                "limit": limit,
                "search_sources": True,
                "search_notes": False,
                "minimum_score": 0.0,
                "notebook_ids": [notebook_id],
            },
        )
        return [
            SearchHit(
                str(result.get("parent_id") or result["id"]),
                str(result["title"]),
                match,
                chunk=str(result["id"]).startswith("source:"),
            )
            for result in data["results"]
            for match in result.get("matches") or []
        ]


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


def _detail(response: httpx.Response) -> str:
    try:
        data = response.json()
    except ValueError:
        return response.text[:200] or response.reason_phrase
    detail = data.get("detail") if isinstance(data, dict) else None
    return str(detail if detail is not None else data)[:500]
