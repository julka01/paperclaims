from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import List, Optional

from .verifier import PaperClaimsVerifier


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify claims from a paper against a provided local artifact bundle."
    )
    parser.add_argument("paper", help="Paper file to verify (.pdf, .md, .markdown, .txt).")
    parser.add_argument(
        "--root",
        "--artifact-root",
        dest="artifact_root",
        help="Root of the provided artifact bundle to inspect for evidence.",
        required=True,
    )
    parser.add_argument(
        "--scope",
        "--artifact-scope",
        dest="artifact_scope",
        help="Optional file or directory under --artifact-root to restrict evidence search.",
    )
    parser.add_argument(
        "--format",
        choices=["text", "json"],
        default="text",
        help="Output format.",
    )
    parser.add_argument(
        "--include-unhandled",
        "--include-unverifiable",
        dest="include_unverifiable",
        action="store_true",
        help="Include claims that are currently unverifiable from the provided artifact bundle.",
    )
    return parser


def _relative(root: Path, path: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def _render_text(results, bundle, paper: Path, include_unverifiable: bool) -> str:
    counts = Counter(result.status for result in results)
    visible = [
        result
        for result in results
        if include_unverifiable or result.status != "unverifiable"
    ]

    lines = [
        f"PaperClaims report for {_relative(bundle.root, paper.resolve())}",
        f"Artifact bundle: {_relative(bundle.root, bundle.root)}",
        f"Artifact scope: {bundle.relative_path(bundle.scope) if bundle.scope is not None else '<full bundle>'}",
        f"Summary: {counts.get('supported', 0)} supported, "
        f"{counts.get('contradicted', 0)} contradicted, "
        f"{counts.get('unclear', 0)} unclear, "
        f"{counts.get('unverifiable', 0)} unverifiable",
    ]

    if not visible:
        lines.append("No claims matched the current verifier set.")
        return "\n".join(lines)

    for result in visible:
        lines.append("")
        lines.append(
            f"[{result.status.upper()}] line {result.claim.line} "
            f"({result.claim.section or 'No Section'})"
        )
        lines.append(f"Claim: {result.claim.text}")
        lines.append(f"Why:   {result.summary}")
        for ev in result.evidence[:3]:
            location = _relative(bundle.root, ev.path)
            if ev.line is not None:
                location = f"{location}:{ev.line}"
            lines.append(f"  - {location}  {ev.snippet}")

    return "\n".join(lines)


def _render_json(results, bundle, paper: Path) -> str:
    payload = {
        "paper": _relative(bundle.root, paper.resolve()),
        "artifact_bundle": bundle.describe(),
        "results": [
            {
                "status": result.status,
                "checker": result.checker,
                "claim": {
                    "line": result.claim.line,
                    "section": result.claim.section,
                    "text": result.claim.text,
                },
                "summary": result.summary,
                "evidence": [
                    {
                        "path": _relative(bundle.root, ev.path),
                        "line": ev.line,
                        "snippet": ev.snippet,
                    }
                    for ev in result.evidence
                ],
            }
            for result in results
        ],
    }
    return json.dumps(payload, indent=2)


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    root = Path(args.artifact_root).resolve()
    paper = Path(args.paper).resolve()

    verifier = PaperClaimsVerifier(root, scope=args.artifact_scope)
    results = verifier.verify_document(paper)

    if args.format == "json":
        print(_render_json(results, verifier.bundle, paper))
    else:
        print(_render_text(results, verifier.bundle, paper, args.include_unverifiable))

    return 0
