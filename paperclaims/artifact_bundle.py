from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Set, Union


TEXT_EXTENSIONS = {
    ".md",
    ".markdown",
    ".txt",
    ".json",
    ".jsonl",
    ".yaml",
    ".yml",
    ".log",
    ".csv",
    ".tsv",
}
PYTHON_EXTENSIONS = {".py"}
CHECKPOINT_EXTENSIONS = {".pt", ".pth", ".ckpt", ".bin", ".safetensors"}


class ArtifactBundle:
    def __init__(self, root: Union[str, Path], scope: Optional[Union[str, Path]] = None):
        self.root = Path(root).resolve()
        self.scope = self._resolve_scope(scope)

    def _resolve_scope(self, scope: Optional[Union[str, Path]]) -> Optional[Path]:
        if scope is None:
            return None
        scope_path = Path(scope)
        if not scope_path.is_absolute():
            scope_path = (self.root / scope_path).resolve()
        else:
            scope_path = scope_path.resolve()
        return scope_path

    def in_scope(self, path: Union[str, Path]) -> bool:
        resolved = Path(path).resolve()
        if self.scope is None:
            return True
        if self.scope.is_file():
            return resolved == self.scope
        try:
            resolved.relative_to(self.scope)
            return True
        except ValueError:
            return False

    def contains(self, path: Union[str, Path]) -> bool:
        resolved = Path(path).resolve()
        try:
            resolved.relative_to(self.root)
            return self.in_scope(resolved)
        except ValueError:
            return False

    def relative_path(self, path: Union[str, Path]) -> str:
        resolved = Path(path).resolve()
        try:
            return str(resolved.relative_to(self.root))
        except ValueError:
            return str(resolved)

    def iter_files(
        self,
        extensions: Optional[Set[str]] = None,
        *,
        ignore_scope: bool = False,
    ) -> List[Path]:
        files: List[Path] = []
        for path in sorted(self.root.rglob("*")):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts:
                continue
            if not ignore_scope and not self.in_scope(path):
                continue
            if extensions is not None and path.suffix.lower() not in extensions:
                continue
            files.append(path.resolve())
        return files

    def files_named(self, names: Sequence[str], *, ignore_scope: bool = False) -> List[Path]:
        files: List[Path] = []
        for name in names:
            path = (self.root / name).resolve()
            if path.exists() and path.is_file() and (ignore_scope or self.in_scope(path)):
                files.append(path)
        return files

    def python_files(self, *, ignore_scope: bool = False) -> List[Path]:
        return self.iter_files(PYTHON_EXTENSIONS, ignore_scope=ignore_scope)

    def text_files(self) -> List[Path]:
        return self.iter_files(TEXT_EXTENSIONS)

    def checkpoint_files(self) -> List[Path]:
        return self.iter_files(CHECKPOINT_EXTENSIONS)

    def nearby_files(
        self,
        source_path: Union[str, Path],
        *,
        extensions: Optional[Set[str]] = None,
    ) -> List[Path]:
        source = Path(source_path).resolve()
        if not self.contains(source):
            return self.iter_files(extensions)

        files: List[Path] = []
        parent = source.parent
        if parent.exists():
            for path in sorted(parent.iterdir()):
                if not path.is_file():
                    continue
                if not self.in_scope(path):
                    continue
                if extensions is not None and path.suffix.lower() not in extensions:
                    continue
                files.append(path.resolve())

        if files:
            return files
        return self.iter_files(extensions)

    def describe(self) -> dict:
        return {
            "root": str(self.root),
            "scope": str(self.scope) if self.scope is not None else None,
        }
