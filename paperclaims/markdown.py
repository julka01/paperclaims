from __future__ import annotations

import re
from pathlib import Path
from typing import List, Sequence, Tuple, Union

from .models import Claim


SKIP_SECTIONS = {"references", "acknowledgements"}


def _clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text.strip())
    return text


def _looks_like_separator(cells: Sequence[str]) -> bool:
    return all(re.fullmatch(r":?-{2,}:?", cell or "-") for cell in cells)


def extract_claims(path: Union[str, Path]) -> List[Claim]:
    source_path = Path(path).resolve()
    lines = source_path.read_text(encoding="utf-8").splitlines()

    claims: List[Claim] = []
    section = ""
    paragraph: List[Tuple[int, str]] = []
    in_code_block = False
    table_header_seen = False
    active_bullet_index = None

    def flush_paragraph() -> None:
        nonlocal paragraph
        if not paragraph:
            return
        line_no = paragraph[0][0]
        text = _clean_text(" ".join(piece for _, piece in paragraph))
        paragraph = []
        if not text:
            return
        if section.lower() in SKIP_SECTIONS:
            return
        claims.append(Claim(source_path=source_path, line=line_no, section=section, text=text))

    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()

        if stripped.startswith("```"):
            flush_paragraph()
            in_code_block = not in_code_block
            table_header_seen = False
            active_bullet_index = None
            continue
        if in_code_block:
            continue

        heading_match = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if heading_match:
            flush_paragraph()
            section = _clean_text(heading_match.group(2))
            table_header_seen = False
            active_bullet_index = None
            continue

        if not stripped:
            flush_paragraph()
            table_header_seen = False
            active_bullet_index = None
            continue

        if stripped.startswith("|") and stripped.endswith("|"):
            flush_paragraph()
            active_bullet_index = None
            cells = [cell.strip() for cell in stripped.strip("|").split("|")]
            if not cells or _looks_like_separator(cells):
                continue
            if not table_header_seen:
                table_header_seen = True
                continue
            if section.lower() in SKIP_SECTIONS:
                continue
            if len(cells) >= 3:
                text = f"{cells[0]} {cells[1]}: {cells[2]}".strip()
            elif len(cells) == 2:
                text = f"{cells[0]}: {cells[1]}"
            else:
                text = cells[0]
            claims.append(Claim(source_path=source_path, line=line_no, section=section, text=_clean_text(text)))
            continue

        bullet_match = re.match(r"^([-*]|\d+\.)\s+(.*)$", stripped)
        if bullet_match:
            flush_paragraph()
            if section.lower() in SKIP_SECTIONS:
                continue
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

        if active_bullet_index is not None and section.lower() not in SKIP_SECTIONS:
            claims[active_bullet_index].text = _clean_text(
                claims[active_bullet_index].text + " " + stripped
            )
            continue

        paragraph.append((line_no, stripped))

    flush_paragraph()
    return claims
