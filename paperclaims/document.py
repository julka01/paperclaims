from __future__ import annotations

from pathlib import Path
from typing import List, Union

from .models import Claim
from . import markdown, pdf


def extract_claims(path: Union[str, Path]) -> List[Claim]:
    source_path = Path(path).resolve()
    suffix = source_path.suffix.lower()

    if suffix in {".md", ".markdown", ".txt"}:
        return markdown.extract_claims(source_path)
    if suffix == ".pdf":
        return pdf.extract_claims(source_path)

    raise ValueError(
        "Unsupported paper format {0!r}. Expected .pdf, .md, .markdown, or .txt.".format(
            suffix or "<none>"
        )
    )
