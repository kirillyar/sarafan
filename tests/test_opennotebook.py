"""The open-notebook client against recorded response shapes. All values are invented."""

import httpx
import pytest
import respx

from sarafan.opennotebook import Job, ModelDefaults, OpenNotebookClient, OpenNotebookError
from tests.opennotebook_fake import URL, FakeOpenNotebook, serve


def test_calls_follow_the_api() -> None:
    fake = FakeOpenNotebook()
    with serve(fake), OpenNotebookClient(URL + "/") as client:
        assert client.url == URL
        assert client.model_defaults() == ModelDefaults(chat="model:chat", embedding="model:embed")
        notebook = client.create_notebook("Cars", "Owners of one car model")
        assert client.notebooks() == [notebook]
        source_id = client.create_source(notebook.id, "Club — Engine", "# Club\n\n## Oil?\n5W-30")
        assert client.processing_status(source_id) == "queued"
        with pytest.raises(OpenNotebookError, match="500: Error embedding content"):
            client.embed_source(source_id)  # not processed yet
        assert client.processing_status(source_id) == "completed"
        command = client.embed_source(source_id)
        assert client.job(command) == Job(status="running", success=None, chunks=0, error="")
        assert client.job(command) == Job(status="completed", success=True, chunks=1, error="")
        assert client.embedded_chunks(source_id) == 1
        assert client.full_text(source_id) == "# Club\n\n## Oil?\n5W-30"
        assert client.delete_source(source_id) is True
        assert client.delete_source(source_id) is False  # already gone
        assert client.processing_status(source_id) is None
        assert client.embedded_chunks(source_id) is None
        assert client.full_text(source_id) is None


def test_failed_job_reports_its_error() -> None:
    fake = FakeOpenNotebook(job_success=False, processing=["completed"])
    with serve(fake), OpenNotebookClient(URL) as client:
        notebook = client.create_notebook("Cars", "")
        source_id = client.create_source(notebook.id, "t", "x")
        assert client.processing_status(source_id) == "completed"
        command = client.embed_source(source_id)
        client.job(command)
        assert client.job(command) == Job(
            status="completed", success=False, chunks=0, error="Embedding count mismatch"
        )
        assert client.job("command:unknown") is None  # the answer for an unknown id


def test_password_is_sent_as_bearer_token() -> None:
    with respx.mock(base_url=URL) as router:
        route = router.get("/api/notebooks").respond(200, json=[])
        with OpenNotebookClient(URL, password="secret") as client:
            client.notebooks()
        assert route.calls.last.request.headers["Authorization"] == "Bearer secret"


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx.Response(401, json={"detail": "Missing authorization"}), "OPEN_NOTEBOOK_PASSWORD"),
        (httpx.Response(422, json={"detail": [{"msg": "field required"}]}), "field required"),
        (httpx.Response(502, text="Bad gateway"), "502: Bad gateway"),
        (httpx.Response(503), "503: Service Unavailable"),
        (httpx.Response(200, text="<html>"), "returned no JSON"),
    ],
)
def test_errors_are_reported(response: httpx.Response, message: str) -> None:
    with respx.mock(base_url=URL) as router:
        router.get("/api/models/defaults").mock(return_value=response)
        with OpenNotebookClient(URL) as client, pytest.raises(OpenNotebookError, match=message):
            client.model_defaults()


def test_unreachable() -> None:
    with respx.mock(base_url=URL) as router:
        router.get("/api/models/defaults").mock(side_effect=httpx.ConnectError("refused"))
        with (
            OpenNotebookClient(URL) as client,
            pytest.raises(OpenNotebookError, match=f"cannot reach open-notebook at {URL}"),
        ):
            client.model_defaults()


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(500, json={"detail": "Database unavailable"}),
        httpx.Response(503, text="restarting"),
    ],
)
def test_only_the_unknown_job_answer_means_unknown(response: httpx.Response) -> None:
    with respx.mock(base_url=URL) as router:
        router.get("/api/commands/jobs/command:x").mock(return_value=response)
        with OpenNotebookClient(URL) as client, pytest.raises(OpenNotebookError) as caught:
            client.job("command:x")
    assert caught.value.status == response.status_code


def test_embedding_without_a_job_is_an_error() -> None:
    with respx.mock(base_url=URL) as router:
        router.post("/api/embed").respond(200, json={"success": True, "command_id": None})
        with OpenNotebookClient(URL) as client, pytest.raises(OpenNotebookError, match="no embed"):
            client.embed_source("source:x")
