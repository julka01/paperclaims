from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Tuple


@dataclass
class Claim:
    source_path: Path
    line: int
    section: str
    text: str


@dataclass
class Evidence:
    path: Path
    line: Optional[int]
    snippet: str


@dataclass
class ValueHit:
    path: Path
    line: int
    value: Any
    snippet: str


@dataclass
class ClassHit:
    path: Path
    line: int
    bases: Tuple[str, ...]
    snippet: str


@dataclass
class VerificationResult:
    claim: Claim
    status: str
    summary: str
    checker: str
    evidence: List[Evidence] = field(default_factory=list)
