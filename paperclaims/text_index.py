from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Union

from .artifact_bundle import ArtifactBundle
from .models import Evidence


@dataclass
class TextArtifact:
    path: Path
    rel_path: str
    lines: List[str]


class TextArtifactIndex:
    def __init__(self, bundle: ArtifactBundle):
        self.bundle = bundle
        self.artifacts: List[TextArtifact] = []
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        for path in self.bundle.text_files():
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                text = path.read_text(encoding="utf-8", errors="replace")
            self.artifacts.append(
                TextArtifact(
                    path=path,
                    rel_path=self.bundle.relative_path(path),
                    lines=text.splitlines(),
                )
            )

    def resolve_files(self, files: Optional[Iterable[Union[str, Path]]]) -> List[TextArtifact]:
        if not files:
            return self.artifacts

        resolved = {Path(item).resolve() for item in files}
        return [artifact for artifact in self.artifacts if artifact.path in resolved]

    def find_lines(
        self,
        pattern: str,
        *,
        files: Optional[Iterable[Union[str, Path]]] = None,
        regex: bool = False,
        flags: int = 0,
        limit: int = 10,
    ) -> List[Evidence]:
        hits: List[Evidence] = []
        artifacts = self.resolve_files(files)
        compiled = re.compile(pattern, flags) if regex else None

        for artifact in artifacts:
            for line_no, line in enumerate(artifact.lines, start=1):
                matched = compiled.search(line) if compiled else pattern in line
                if not matched:
                    continue
                hits.append(Evidence(path=artifact.path, line=line_no, snippet=line.strip()))
                if len(hits) >= limit:
                    return hits
        return hits

    def find_files(
        self,
        pattern: str,
        *,
        regex: bool = False,
        flags: int = 0,
        limit: int = 10,
    ) -> List[Evidence]:
        hits: List[Evidence] = []
        compiled = re.compile(pattern, flags) if regex else None

        for artifact in self.artifacts:
            haystack = artifact.path.name if regex else artifact.path.name.lower()
            matched = compiled.search(artifact.path.name) if compiled else pattern.lower() in haystack
            if not matched:
                continue
            hits.append(Evidence(path=artifact.path, line=None, snippet=artifact.path.name))
            if len(hits) >= limit:
                return hits
        return hits
