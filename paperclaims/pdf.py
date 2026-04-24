from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional, Tuple, Union

from pypdf import PdfReader

from .models import Claim


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def _looks_like_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 80:
        return False
    if stripped.endswith((".", ":", ";", ",")):
        return False
    if len(stripped.split()) > 8:
        return False
    if stripped.isupper():
        return True
    return bool(re.fullmatch(r"[A-Z][A-Za-z0-9/&()' \-]{2,}", stripped))


def _looks_like_standalone_claim(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 160:
        return False
    if ":" not in stripped:
        return False
    prefix, _ = stripped.split(":", 1)
    prefix_words = prefix.strip().split()
    if not prefix_words or len(prefix_words) > 8:
        return False
    return all(re.fullmatch(r"[A-Za-z0-9_()\-/+.`]+", word) for word in prefix_words)


def extract_claims(path: Union[str, Path]) -> List[Claim]:
    source_path = Path(path).resolve()
    reader = PdfReader(str(source_path))

    claims: List[Claim] = []

    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        claims.extend(_extract_page_claims(source_path, page_no, text))

    return claims


def _extract_page_claims(source_path: Path, page_no: int, text: str) -> List[Claim]:
    lines = text.splitlines()
    claims: List[Claim] = []
    section = "Page {0}".format(page_no)
    paragraph: List[Tuple[int, str]] = []
    active_bullet_index: Optional[int] = None

    def flush_paragraph() -> None:
        nonlocal paragraph
        if not paragraph:
            return
        line_no = paragraph[0][0]
        text_value = _clean_text(" ".join(piece for _, piece in paragraph))
        paragraph = []
        if not text_value:
            return
        claims.append(
            Claim(
                source_path=source_path,
                line=line_no,
                section=section,
                text=text_value,
            )
        )

    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()

        if not stripped:
            flush_paragraph()
            active_bullet_index = None
            continue

        if _looks_like_heading(stripped):
            flush_paragraph()
            section = stripped
            active_bullet_index = None
            continue

        bullet_match = re.match(r"^([•\-*]|\d+\.)\s+(.*)$", stripped)
        if bullet_match:
            flush_paragraph()
            claims.append(
                Claim(
                    source_path=source_path,
                    line=line_no,
                    section=section,
                    text=_clean_text(bullet_match.group(2)),
                )
            )
            active_bullet_index = len(claims) - 1
            continue

        if _looks_like_standalone_claim(stripped):
            flush_paragraph()
            claims.append(
                Claim(
                    source_path=source_path,
                    line=line_no,
                    section=section,
                    text=_clean_text(stripped),
                )
            )
            active_bullet_index = None
            continue

        if active_bullet_index is not None:
            prior = claims[active_bullet_index].text
            joiner = "" if prior.endswith("-") else " "
            claims[active_bullet_index].text = _clean_text(
                prior.rstrip("-") + joiner + stripped
            )
            continue

        if paragraph and paragraph[-1][1].endswith("-"):
            paragraph[-1] = (paragraph[-1][0], paragraph[-1][1].rstrip("-") + stripped)
        else:
            paragraph.append((line_no, stripped))

    flush_paragraph()
    return claims
