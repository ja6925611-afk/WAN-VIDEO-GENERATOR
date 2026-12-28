"""Small JSON-backed job store for the single-worker starter deployment."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

_STORE = Path(os.getenv("WAN_JOB_STORE", "/data/jobs"))
_LOCK = Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _path(job_id: str) -> Path:
    return _STORE / f"{job_id}.json"


def save_job(job: dict[str, Any]) -> None:
    _STORE.mkdir(parents=True, exist_ok=True)
    job["updated_at"] = _now()
    target = _path(job["id"])
    temporary = target.with_suffix(".tmp")
    with _LOCK:
        temporary.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(target)


def get_job(job_id: str) -> dict[str, Any] | None:
    target = _path(job_id)
    if not target.is_file():
        return None
    with _LOCK:
        return json.loads(target.read_text(encoding="utf-8"))


def list_jobs(limit: int = 50) -> list[dict[str, Any]]:
    _STORE.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        paths = sorted(_STORE.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        return [json.loads(p.read_text(encoding="utf-8")) for p in paths[:limit]]
