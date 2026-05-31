"""In-memory, per-session artifact store — temporary by design.

Large tool outputs are held in RAM, keyed by a short id. Nothing touches disk:
the store is created at the start of a run and dropped when the run ends, so every
artifact is gone the moment the session ends. The loop passes small descriptors
(id + preview) between steps and only hydrates full content via get() when
perception says a step actually needs it.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Optional


@dataclass
class Artifact:
    id: str
    content: str
    mime: str = "text/plain"
    summary: str = ""

    @property
    def size(self) -> int:
        return len(self.content)


class ArtifactStore:
    """Holds artifacts for one session, in memory only."""

    def __init__(self) -> None:
        self._data: dict[str, Artifact] = {}

    def put(self, content: str, mime: str = "text/plain", summary: str = "") -> str:
        # Content hash → stable id + automatic dedup (same fetch ⇒ same artifact).
        aid = "art:" + hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
        if aid not in self._data:
            self._data[aid] = Artifact(id=aid, content=content, mime=mime,
                                       summary=summary or content[:200])
        return aid

    def get(self, artifact_id: str) -> Optional[Artifact]:
        return self._data.get(artifact_id)

    def __contains__(self, artifact_id: str) -> bool:
        return artifact_id in self._data

    def __len__(self) -> int:
        return len(self._data)
