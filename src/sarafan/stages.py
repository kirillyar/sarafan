"""Fingerprints describing the inputs from which stage results were built."""

import hashlib
import json
from typing import Literal

from sarafan.errors import SarafanError
from sarafan.storage import Store
from sarafan.workspace import Workspace

Prerequisite = Literal["prefilter", "windows", "cards"]


def fingerprint(*inputs: object) -> str:
    payload = json.dumps(inputs, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def prefilter_input(workspace: Workspace) -> str:
    try:
        with workspace.export.open("rb") as stream:
            export_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError as exc:
        raise SarafanError(f"cannot read export {workspace.export}: {exc.strerror}") from exc
    return fingerprint("prefilter", export_hash, sorted(set(workspace.config.bots)))


def windows_input(prefilter: str, size: int, step: int, max_tokens: int) -> str:
    return fingerprint("windows", prefilter, size, step, max_tokens)


def cards_input(windows: str, request: str) -> str:
    return fingerprint("cards", windows, request)


def _require(store: Store, stage: Prerequisite, expected: str) -> str:
    if store.load_stage_input(stage) != expected:
        raise SarafanError(
            f"{stage} results are missing or out of date; run `sarafan {stage}` first"
        )
    return expected


def require_prefilter(workspace: Workspace, store: Store) -> str:
    return _require(store, "prefilter", prefilter_input(workspace))


def require_windows(workspace: Workspace, store: Store) -> str:
    upstream = require_prefilter(workspace, store)
    config = workspace.config
    return _require(
        store,
        "windows",
        windows_input(upstream, config.window_size, config.window_step, config.window_max_tokens),
    )


def require_cards(store: Store, windows: str, request: str) -> str:
    return _require(store, "cards", cards_input(windows, request))
