from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from paperclaims.document import extract_claims
from paperclaims.models import Claim
from paperclaims.verifier import PaperClaimsVerifier


def _fixture_root() -> Path:
    return Path(__file__).resolve().parents[1] / "fixtures" / "smoothsplatnet_bundle"


class PaperClaimsIntegrationTest(unittest.TestCase):
    def test_smoothsplatnet_report_has_supported_claims(self):
        root = _fixture_root()
        paper = root / "models" / "smoothsplatnet" / "training_process.md"

        verifier = PaperClaimsVerifier(root)
        results = verifier.verify_markdown(paper)

        status_by_text = {result.claim.text: result.status for result in results}

        self.assertEqual(
            status_by_text["Optimizer: `AdamW`[8]"],
            "supported",
        )
        self.assertEqual(
            status_by_text["Peak learning rate: `3e-4`"],
            "supported",
        )
        self.assertEqual(
            status_by_text["Weight decay: `1e-5`"],
            "supported",
        )
        self.assertEqual(
            status_by_text["Validation split: geometry-based holdout, `10%`"],
            "supported",
        )

    def test_paper_style_scientific_notation_is_parsed(self):
        verifier = PaperClaimsVerifier(_fixture_root())

        self.assertAlmostEqual(verifier._parse_numeric("2 · 10⁻³"), 0.002)
        self.assertAlmostEqual(verifier._parse_numeric("10⁻²"), 0.01)

    def test_extract_claims_from_pdf(self):
        pdf_bytes = self._build_pdf(
            [
                "Training Recipe",
                "",
                "Optimizer: AdamW",
                "Peak learning rate: 3e-4",
            ]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "paper.pdf"
            pdf_path.write_bytes(pdf_bytes)

            claims = extract_claims(pdf_path)

        claim_texts = [claim.text for claim in claims]
        self.assertIn("Optimizer: AdamW", claim_texts)
        self.assertIn("Peak learning rate: 3e-4", claim_texts)

    def test_markdown_extraction_skips_references_and_keeps_multiline_bullets(self):
        markdown = """# Training Recipe

- Optimizer: AdamW
  with decoupled weight decay

```python
loss = "ignore me"
```

| Component | Value |
| --- | --- |
| Epochs | 150 |

# References

- This should be skipped
"""

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "paper.md"
            path.write_text(markdown, encoding="utf-8")
            claims = extract_claims(path)

        claim_texts = [claim.text for claim in claims]
        self.assertIn("Optimizer: AdamW with decoupled weight decay", claim_texts)
        self.assertIn("Epochs: 150", claim_texts)
        self.assertNotIn('loss = "ignore me"', claim_texts)
        self.assertNotIn("This should be skipped", claim_texts)

    def test_unsupported_document_format_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "paper.rst"
            path.write_text("Optimizer: AdamW", encoding="utf-8")
            with self.assertRaises(ValueError):
                extract_claims(path)

    def test_external_pdf_can_verify_repo_architecture_claims(self):
        with tempfile.TemporaryDirectory() as repo_dir, tempfile.TemporaryDirectory() as doc_dir:
            repo_root = Path(repo_dir)
            self._write_text(
                repo_root / "train.py",
                "\n".join(
                    [
                        "import argparse",
                        "",
                        "def parse_args():",
                        "    p = argparse.ArgumentParser()",
                        '    p.add_argument("--split-by", default="geometry")',
                        "    return p.parse_args()",
                    ]
                ),
            )
            self._write_text(
                repo_root / "models" / "demo" / "backbone.py",
                "\n".join(
                    [
                        "import torch",
                        "import torch.nn as nn",
                        "import torch.nn.functional as F",
                        "",
                        "class AdaptiveCoordinateWarp(nn.Module):",
                        "    def __init__(self):",
                        "        super().__init__()",
                        "        self.x_logits = nn.Parameter(torch.zeros(4))",
                        "",
                        "    def forward(self, x):",
                        "        weights = F.softmax(self.x_logits, dim=0)",
                        "        return torch.cumsum(weights, dim=0)",
                    ]
                ),
            )

            pdf_path = Path(doc_dir) / "paper.pdf"
            pdf_path.write_bytes(
                self._build_pdf(
                    [
                        "Backbone Summary",
                        "",
                        "A learned monotonic per-axis coordinate warp to adapt the fixed voxel grid.",
                    ]
                )
            )

            verifier = PaperClaimsVerifier(repo_root)
            results = verifier.verify_document(pdf_path)

        supported_claims = [result.claim.text for result in results if result.status == "supported"]
        self.assertIn(
            "A learned monotonic per-axis coordinate warp to adapt the fixed voxel grid.",
            supported_claims,
        )

    def test_geometry_split_claim_is_supported(self):
        with tempfile.TemporaryDirectory() as repo_dir:
            repo_root = Path(repo_dir)
            self._write_text(
                repo_root / "train.py",
                "\n".join(
                    [
                        "import argparse",
                        "",
                        "def parse_args():",
                        "    p = argparse.ArgumentParser()",
                        '    p.add_argument("--split-by", default="geometry")',
                        "    return p.parse_args()",
                    ]
                ),
            )
            claim = Claim(
                source_path=repo_root / "paper.md",
                line=1,
                section="Training",
                text="Split by geometry.",
            )

            verifier = PaperClaimsVerifier(repo_root)
            result = verifier.verify_claim(claim)

        self.assertEqual(result.status, "supported")
        self.assertEqual(result.checker, "geometry_split")

    def test_non_code_artifact_can_support_training_value_claim(self):
        with tempfile.TemporaryDirectory() as repo_dir:
            repo_root = Path(repo_dir)
            self._write_text(
                repo_root / "configs" / "train_config.json",
                '{\n  "lr": 0.0003,\n  "weight_decay": 0.00001\n}\n',
            )
            claim = Claim(
                source_path=Path("/tmp/paper.pdf"),
                line=1,
                section="Training Recipe",
                text="Peak learning rate: 3e-4",
            )

            verifier = PaperClaimsVerifier(repo_root)
            result = verifier.verify_claim(claim)

        self.assertEqual(result.status, "supported")
        self.assertEqual(result.checker, "lr")
        self.assertTrue(any("train_config.json" in str(ev.path) for ev in result.evidence))

    def test_scope_restricts_external_pdf_evidence_search(self):
        with tempfile.TemporaryDirectory() as repo_dir, tempfile.TemporaryDirectory() as doc_dir:
            repo_root = Path(repo_dir)
            self._write_text(
                repo_root / "models" / "alpha" / "backbone.py",
                "\n".join(
                    [
                        "import torch",
                        "import torch.nn as nn",
                        "import torch.nn.functional as F",
                        "",
                        "class AdaptiveCoordinateWarp(nn.Module):",
                        "    def forward(self, x):",
                        "        weights = F.softmax(torch.zeros(4), dim=0)",
                        "        return torch.cumsum(weights, dim=0)",
                    ]
                ),
            )
            self._write_text(
                repo_root / "models" / "beta" / "backbone.py",
                "\n".join(
                    [
                        "import torch",
                        "import torch.nn as nn",
                        "import torch.nn.functional as F",
                        "",
                        "class AdaptiveCoordinateWarp(nn.Module):",
                        "    def forward(self, x):",
                        "        weights = F.softmax(torch.zeros(8), dim=0)",
                        "        return torch.cumsum(weights, dim=0)",
                    ]
                ),
            )

            pdf_path = Path(doc_dir) / "paper.pdf"
            pdf_path.write_bytes(
                self._build_pdf(
                    [
                        "Backbone Summary",
                        "",
                        "A learned monotonic per-axis coordinate warp to adapt the fixed voxel grid.",
                    ]
                )
            )

            verifier = PaperClaimsVerifier(repo_root, scope="models/beta")
            results = verifier.verify_document(pdf_path)

        supported = [result for result in results if result.status == "supported"]
        self.assertEqual(len(supported), 1)
        self.assertTrue(
            any("models/beta/backbone.py" in str(ev.path) for ev in supported[0].evidence),
            supported[0].evidence,
        )

    def test_cli_json_output_is_valid(self):
        root = _fixture_root()
        paper = root / "models" / "smoothsplatnet" / "training_process.md"

        output = subprocess.check_output(
            [
                "python3",
                "-m",
                "paperclaims",
                str(paper),
                "--root",
                str(root),
                "--format",
                "json",
            ],
            text=True,
        )
        payload = json.loads(output)

        self.assertEqual(payload["paper"], "models/smoothsplatnet/training_process.md")
        self.assertTrue(any(item["status"] == "supported" for item in payload["results"]))

    def test_generic_ensemble_mentions_do_not_trigger_repo_ensemble_checker(self):
        root = _fixture_root()
        verifier = PaperClaimsVerifier(root, scope="models/smoothsplatnet")
        claim = Claim(
            source_path=Path("/tmp/paper.pdf"),
            line=1,
            section="Abstract",
            text="An ensemble of these residual nets achieves 3.57% error on ImageNet.",
        )

        result = verifier.verify_claim(claim)

        self.assertEqual(result.status, "unverifiable")

    def test_acknowledgement_members_do_not_trigger_ensemble_checker(self):
        root = _fixture_root()
        verifier = PaperClaimsVerifier(root, scope="models/smoothsplatnet")
        claim = Claim(
            source_path=Path("/tmp/paper.pdf"),
            line=1,
            section="Acknowledgements",
            text="Sylvain Gugger, Anand Saha, Jeremy Howard and other members of fast.ai helped shape the project.",
        )

        result = verifier.verify_claim(claim)

        self.assertEqual(result.status, "unverifiable")

    def test_resnet_does_not_trigger_unet_checker(self):
        root = _fixture_root()
        verifier = PaperClaimsVerifier(root, scope="models/smoothsplatnet")
        claim = Claim(
            source_path=Path("/tmp/paper.pdf"),
            line=1,
            section="Results",
            text="ResNet-50 and PReLU-net achieve strong results on ImageNet.",
        )

        result = verifier.verify_claim(claim)

        self.assertEqual(result.status, "unverifiable")

    @staticmethod
    def _build_pdf(lines):
        content_lines = ["BT", "/F1 12 Tf", "72 720 Td"]
        first = True
        for line in lines:
            if not first:
                content_lines.append("0 -16 Td")
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            content_lines.append("({0}) Tj".format(escaped))
            first = False
        content_lines.append("ET")
        stream = "\n".join(content_lines).encode("latin-1")

        objects = []
        objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
        objects.append(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n")
        objects.append(
            b"3 0 obj\n"
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\n"
            b"endobj\n"
        )
        objects.append(
            b"4 0 obj\n<< /Length "
            + str(len(stream)).encode("ascii")
            + b" >>\nstream\n"
            + stream
            + b"\nendstream\nendobj\n"
        )
        objects.append(b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")

        pdf = bytearray(b"%PDF-1.4\n")
        offsets = [0]
        for obj in objects:
            offsets.append(len(pdf))
            pdf.extend(obj)

        xref_start = len(pdf)
        pdf.extend("xref\n0 6\n".encode("ascii"))
        pdf.extend("0000000000 65535 f \n".encode("ascii"))
        for offset in offsets[1:]:
            pdf.extend("{0:010d} 00000 n \n".format(offset).encode("ascii"))
        pdf.extend("trailer\n<< /Root 1 0 R /Size 6 >>\n".encode("ascii"))
        pdf.extend("startxref\n{0}\n%%EOF\n".format(xref_start).encode("ascii"))
        return bytes(pdf)

    @staticmethod
    def _write_text(path: Path, text: str):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
