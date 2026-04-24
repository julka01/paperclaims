from __future__ import annotations

import math
import re
from pathlib import Path
from typing import List, Optional, Union

from .artifact_bundle import ArtifactBundle, CHECKPOINT_EXTENSIONS, TEXT_EXTENSIONS
from .document import extract_claims
from .models import Claim, Evidence, VerificationResult
from .python_index import WorkspaceIndex
from .text_index import TextArtifactIndex


NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}

SUPERSCRIPT_TRANSLATION = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")


class PaperClaimsVerifier:
    def __init__(self, root: Union[str, Path], scope: Optional[Union[str, Path]] = None):
        self.bundle = ArtifactBundle(root, scope=scope)
        self.root = self.bundle.root
        self.scope = self.bundle.scope
        self.index = WorkspaceIndex(self.bundle)
        self.text_index = TextArtifactIndex(self.bundle)

    def _candidate_model_files(self) -> List[Path]:
        return [module.path for module in self.index.modules if self.bundle.in_scope(module.path)]

    def verify_markdown(self, markdown_path: Union[str, Path]) -> List[VerificationResult]:
        return self.verify_document(markdown_path)

    def verify_document(self, document_path: Union[str, Path]) -> List[VerificationResult]:
        return self.verify_claims(extract_claims(document_path))

    def verify_claims(self, claims: List[Claim]) -> List[VerificationResult]:
        return [self.verify_claim(claim) for claim in claims]

    def verify_claim(self, claim: Claim) -> VerificationResult:
        for checker in (
            self._check_entrypoint,
            self._check_instantiation,
            self._check_ensemble,
            self._check_optimizer,
            self._check_learning_rate,
            self._check_weight_decay,
            self._check_warmup_epochs,
            self._check_epochs_and_patience_bundle,
            self._check_max_epochs,
            self._check_patience,
            self._check_validation_fraction,
            self._check_geometry_split,
            self._check_loss,
            self._check_no_slip,
            self._check_architecture_components,
            self._check_checkpoint_artifacts,
        ):
            result = checker(claim)
            if result is not None:
                return result

        return VerificationResult(
            claim=claim,
            status="unverifiable",
            summary="No current verifier could decide this claim from the provided artifact bundle.",
            checker="artifact_gap",
        )

    def _result(
        self,
        claim: Claim,
        status: str,
        summary: str,
        checker: str,
        evidence: Optional[List[Evidence]] = None,
    ) -> VerificationResult:
        return VerificationResult(
            claim=claim,
            status=status,
            summary=summary,
            checker=checker,
            evidence=evidence or [],
        )

    def _files_for_claim(self, claim: Claim) -> List[Path]:
        claim_source = claim.source_path.resolve()
        if not self.bundle.contains(claim_source):
            files = self._candidate_model_files()
            for training_file in self._training_files():
                if training_file not in files:
                    files.append(training_file)
            return files

        files: List[Path] = []
        for path in self.bundle.nearby_files(claim_source, extensions={".py"}):
            files.append(path)

        if not files:
            files.extend(self._candidate_model_files())

        for candidate in ("train.py", "train_modal.py", "evaluate.py"):
            path = self.root / candidate
            if path.exists():
                files.append(path)
        return files

    def _text_artifacts_for_claim(self, claim: Claim) -> List[Path]:
        return self.bundle.nearby_files(claim.source_path, extensions=TEXT_EXTENSIONS)

    def _checkpoint_artifacts_for_claim(self, claim: Claim) -> List[Path]:
        return self.bundle.nearby_files(claim.source_path, extensions=CHECKPOINT_EXTENSIONS)

    def _training_files(self) -> List[Path]:
        return self.bundle.files_named(
            ("train.py", "train_modal.py", "train_lightning.py", "evaluate.py"),
            ignore_scope=True,
        )

    def _parse_numeric(self, text: str) -> Optional[float]:
        cleaned = text.strip().strip("`").strip(".,)")
        cleaned = cleaned.replace("−", "-")
        cleaned = cleaned.translate(SUPERSCRIPT_TRANSLATION)
        sci_match = re.match(r"^([0-9.]+)\s*[·×x*]\s*10\s*\^?\s*(-?\d+)$", cleaned)
        if sci_match:
            base = float(sci_match.group(1))
            exponent = int(sci_match.group(2))
            return base * (10 ** exponent)
        power_match = re.match(r"^10\s*\^?\s*(-?\d+)$", cleaned)
        if power_match:
            return 10 ** int(power_match.group(1))
        cleaned = cleaned.replace("×10", "e")
        cleaned = cleaned.replace("x10", "e")
        cleaned = cleaned.replace("·10", "e")
        if cleaned.endswith("%"):
            try:
                return float(cleaned[:-1]) / 100.0
            except ValueError:
                return None
        try:
            return float(cleaned)
        except ValueError:
            return None

    def _parse_expected_count(self, text: str) -> Optional[int]:
        digit_match = re.search(
            r"\b(\d+)\s*(?:-| )?(?:member|members|checkpoint|checkpoints|seed|seeds|model|models)\b",
            text,
            flags=re.IGNORECASE,
        )
        if digit_match:
            return int(digit_match.group(1))
        lowered = text.lower()
        for word, value in NUMBER_WORDS.items():
            if re.search(
                rf"\b{word}\s+(?:member|members|checkpoint|checkpoints|seed|seeds|model|models)\b",
                lowered,
            ):
                return value
        return None

    def _values_close(self, expected: float, observed: float) -> bool:
        return math.isclose(expected, observed, rel_tol=1e-8, abs_tol=1e-12)

    def _claim_contains_keyword(self, text: str, keyword: str) -> bool:
        escaped = re.escape(keyword)
        escaped = escaped.replace(r"\ ", r"\s+")
        pattern = r"(?<!\w){0}(?!\w)".format(escaped)
        return re.search(pattern, text, flags=re.IGNORECASE) is not None

    def _value_tokens(self, expected: Union[float, str]) -> List[str]:
        if isinstance(expected, str):
            return [expected]

        if float(expected).is_integer():
            return [str(int(expected)), str(float(expected))]

        tokens = {
            str(expected),
            format(expected, "g"),
            format(expected, ".6g"),
            format(expected, ".6f").rstrip("0").rstrip("."),
        }
        if expected != 0:
            sci = "{0:.0e}".format(expected)
            mantissa, exponent = sci.split("e")
            exp_value = int(exponent)
            tokens.add("{0}e{1}".format(mantissa, exp_value))
            tokens.add("{0}e{1:+d}".format(mantissa, exp_value))
        return [token for token in tokens if token]

    def _collect_training_value_hits(
        self,
        *,
        flag: Optional[str] = None,
        param_name: Optional[str] = None,
    ):
        hits = []
        training_files = self._training_files()

        if flag is not None:
            hits.extend(self.index.find_argument_defaults(flag, files=training_files))
        if param_name is not None:
            hits.extend(self.index.find_parameter_defaults(param_name, files=training_files))

        deduped = []
        seen = set()
        for hit in hits:
            key = (hit.path, hit.line, repr(hit.value))
            if key in seen:
                continue
            seen.add(key)
            deduped.append(hit)
        return deduped

    def _collect_text_value_evidence(
        self,
        claim: Claim,
        *,
        aliases: List[str],
        expected: Union[float, str],
        limit: int = 10,
    ) -> List[Evidence]:
        files = [
            path
            for path in self._text_artifacts_for_claim(claim)
            if path.resolve() != claim.source_path.resolve()
        ]
        if not files:
            return []

        value_tokens = self._value_tokens(expected)
        hits: List[Evidence] = []
        seen = set()

        for alias in aliases:
            alias_pattern = re.escape(alias).replace(r"\ ", r"\s+")
            for token in value_tokens:
                token_pattern = re.escape(token)
                patterns = [
                    r"{0}[^\n]{{0,80}}{1}".format(alias_pattern, token_pattern),
                    r"{0}[^\n]{{0,80}}{1}".format(token_pattern, alias_pattern),
                ]
                for pattern in patterns:
                    for evidence in self.text_index.find_lines(
                        pattern,
                        files=files,
                        regex=True,
                        flags=re.IGNORECASE,
                        limit=limit,
                    ):
                        key = (evidence.path, evidence.line, evidence.snippet)
                        if key in seen:
                            continue
                        seen.add(key)
                        hits.append(evidence)
                        if len(hits) >= limit:
                            return hits
        return hits

    def _evidence_from_paths(self, paths: List[Path], *, limit: int = 10) -> List[Evidence]:
        return [Evidence(path=path, line=None, snippet=path.name) for path in paths[:limit]]

    def _verify_training_value(
        self,
        claim: Claim,
        *,
        flag: Optional[str],
        param_name: Optional[str],
        expected: Union[float, str],
        checker: str,
        label: str,
    ) -> VerificationResult:
        hits = self._collect_training_value_hits(flag=flag, param_name=param_name)
        evidence = [Evidence(hit.path, hit.line, hit.snippet) for hit in hits]
        alias_candidates = [label.lower()]
        if flag is not None:
            alias_candidates.append(flag.lstrip("-").replace("-", " "))
            alias_candidates.append(flag.lstrip("-"))
        if param_name is not None:
            alias_candidates.append(param_name.replace("_", " "))
            alias_candidates.append(param_name)
        text_hits = self._collect_text_value_evidence(
            claim,
            aliases=[alias for alias in alias_candidates if alias],
            expected=expected,
        )
        if not hits:
            if text_hits:
                return self._result(
                    claim,
                    "supported",
                    f"Found {label.lower()}={expected!r} in non-code artifact files from the provided bundle.",
                    checker,
                    text_hits[:3],
                )
            target = flag or param_name or label
            return self._result(claim, "unclear", f"Could not locate defaults for {target}.", checker)

        matching_hits = []
        for hit in hits:
            observed = hit.value
            if isinstance(expected, float) and isinstance(observed, (int, float)):
                if self._values_close(expected, float(observed)):
                    matching_hits.append(hit)
            elif observed == expected:
                matching_hits.append(hit)

        if matching_hits:
            matched_values = []
            for hit in hits:
                value = hit.value
                if value not in matched_values:
                    matched_values.append(value)
            summary = f"Found {label.lower()}={expected!r} in the training code."
            if len(matched_values) > 1:
                summary += f" Other defaults also exist: {matched_values!r}."
            return self._result(
                claim,
                "supported",
                summary,
                checker,
                [Evidence(hit.path, hit.line, hit.snippet) for hit in matching_hits[:3]],
            )

        if text_hits:
            return self._result(
                claim,
                "supported",
                f"Found {label.lower()}={expected!r} in non-code artifact files from the provided bundle.",
                checker,
                text_hits[:3],
            )

        candidates = []
        for hit in hits:
            if hit.value not in candidates:
                candidates.append(hit.value)
        return self._result(
            claim,
            "contradicted",
            f"{label} claims {expected!r}, but the code only exposes defaults {candidates!r}.",
            checker,
            evidence,
        )

    def _check_entrypoint(self, claim: Claim) -> Optional[VerificationResult]:
        lowered = claim.text.lower()
        if "entrypoint" not in lowered:
            return None

        symbol_match = re.search(r"`?([A-Za-z_][A-Za-z0-9_]*)\(\)`?", claim.text)
        path_match = re.search(r"`([^`]+\.py)`", claim.text)
        if not symbol_match or not path_match:
            return self._result(
                claim,
                "unclear",
                "Matched an entrypoint claim but could not parse the symbol and file path.",
                "entrypoint",
            )

        symbol = symbol_match.group(1)
        rel_path = Path(path_match.group(1))
        file_path = (self.root / rel_path).resolve()
        if not file_path.exists():
            return self._result(
                claim,
                "contradicted",
                f"Claim references {rel_path}, but that file does not exist under {self.root}.",
                "entrypoint",
            )

        class_hits = self.index.find_classes(symbol, files=[file_path])
        evidence = [Evidence(hit.path, hit.line, hit.snippet) for hit in class_hits]
        if class_hits:
            return self._result(
                claim,
                "supported",
                f"Found {symbol} defined in {rel_path}.",
                "entrypoint",
                evidence,
            )

        return self._result(
            claim,
            "contradicted",
            f"Could not find class {symbol} in {rel_path}.",
            "entrypoint",
        )

    def _check_instantiation(self, claim: Claim) -> Optional[VerificationResult]:
        lowered = claim.text.lower()
        if "instantiated without arguments" not in lowered:
            return None

        files = self._files_for_claim(claim)
        hits = self.index.find_lines("__init__(self)", files=files)
        if hits:
            return self._result(
                claim,
                "supported",
                "Found a zero-argument __init__ signature in the model files.",
                "instantiation",
                hits,
            )
        return self._result(
            claim,
            "unclear",
            "Did not find a simple zero-argument __init__ signature in nearby model files.",
            "instantiation",
        )

    def _check_ensemble(self, claim: Claim) -> Optional[VerificationResult]:
        lowered = claim.text.lower()
        repo_ensemble_markers = (
            "equal-weight",
            "checkpoint",
            "checkpoints",
            "ensemble member",
            "ensemble members",
            "member ensemble",
            "averaged equally",
        )
        if "ensemble" not in lowered and not any(self._claim_contains_keyword(claim.text, marker) for marker in repo_ensemble_markers):
            return None
        if "ensemble" in lowered and not any(self._claim_contains_keyword(claim.text, marker) for marker in repo_ensemble_markers):
            return None

        files = self._files_for_claim(claim)
        assignment_hits = self.index.find_assignments("CHECKPOINT_NAMES", files=files)
        assign_evidence = [Evidence(hit.path, hit.line, hit.snippet) for hit in assignment_hits]
        weight_hits = self.index.find_lines(
            r"pred_sum\s*/\s*len\(self\.members\)",
            files=files,
            regex=True,
        )

        observed_count = None
        for hit in assignment_hits:
            if isinstance(hit.value, (tuple, list)):
                observed_count = len(hit.value)
                break

        expected_count = self._parse_expected_count(claim.text)
        evidence = assign_evidence + weight_hits

        if observed_count is None and not weight_hits:
            return self._result(
                claim,
                "unclear",
                "Matched an ensemble claim but did not find checkpoint or averaging evidence.",
                "ensemble",
            )

        if expected_count is not None and observed_count is not None and expected_count != observed_count:
            return self._result(
                claim,
                "contradicted",
                f"Claim says {expected_count} ensemble members, but CHECKPOINT_NAMES has {observed_count}.",
                "ensemble",
                evidence,
            )

        if "equal-weight" in lowered and not weight_hits:
            return self._result(
                claim,
                "unclear",
                "Found checkpoint members, but not an explicit equal-weight averaging line.",
                "ensemble",
                evidence,
            )

        count_text = f"{observed_count} checkpoints" if observed_count is not None else "checkpoint members"
        return self._result(
            claim,
            "supported",
            f"Found {count_text} and explicit averaging across members.",
            "ensemble",
            evidence,
        )

    def _check_optimizer(self, claim: Claim) -> Optional[VerificationResult]:
        match = re.search(r"optimizer:\s*`?([A-Za-z_][A-Za-z0-9_]*)`?", claim.text, flags=re.IGNORECASE)
        if not match:
            return None
        optimizer_name = match.group(1)
        hits = self.index.find_lines(optimizer_name, files=self._training_files())
        if not hits:
            return self._result(
                claim,
                "contradicted",
                f"Could not find {optimizer_name} in the training code.",
                "optimizer",
            )

        extra_checks = []
        lr_match = re.search(r"(?:learning rate|lr)\s*[=:]?\s*([0-9.eE+\-·×x*⁰¹²³⁴⁵⁶⁷⁸⁹⁻\s]+)", claim.text, flags=re.IGNORECASE)
        if lr_match:
            expected_lr = self._parse_numeric(lr_match.group(1))
            if expected_lr is not None:
                extra_checks.append(
                    self._verify_training_value(
                        claim,
                        flag="--lr",
                        param_name="lr",
                        expected=expected_lr,
                        checker="optimizer",
                        label="Learning rate",
                    )
                )

        wd_match = re.search(r"(?:weight[_ -]?decay)\s*[=:]?\s*([0-9.eE+\-·×x*⁰¹²³⁴⁵⁶⁷⁸⁹⁻\s]+)", claim.text, flags=re.IGNORECASE)
        if wd_match:
            expected_wd = self._parse_numeric(wd_match.group(1))
            if expected_wd is not None:
                extra_checks.append(
                    self._verify_training_value(
                        claim,
                        flag="--weight-decay",
                        param_name="weight_decay",
                        expected=expected_wd,
                        checker="optimizer",
                        label="Weight decay",
                    )
                )

        failing_checks = [check for check in extra_checks if check.status != "supported"]
        if failing_checks:
            merged_evidence = hits[:2]
            summaries = []
            status = "unclear"
            for check in failing_checks:
                summaries.append(check.summary)
                merged_evidence.extend(check.evidence)
                if check.status == "contradicted":
                    status = "contradicted"
            return self._result(
                claim,
                status,
                " ".join(summaries),
                "optimizer",
                merged_evidence[:4],
            )

        if hits:
            return self._result(
                claim,
                "supported",
                f"Found {optimizer_name} imported and used in the training code.",
                "optimizer",
                hits[:3],
            )

    def _check_learning_rate(self, claim: Claim) -> Optional[VerificationResult]:
        match = re.search(r"peak learning rate:\s*`?([^`\s]+)`?", claim.text, flags=re.IGNORECASE)
        if not match:
            return None
        expected = self._parse_numeric(match.group(1))
        if expected is None:
            return self._result(claim, "unclear", "Could not parse the claimed peak learning rate.", "lr")
        return self._verify_training_value(
            claim,
            flag="--lr",
            param_name="lr",
            expected=expected,
            checker="lr",
            label="Peak learning rate",
        )

    def _check_weight_decay(self, claim: Claim) -> Optional[VerificationResult]:
        match = re.search(r"weight decay:\s*`?([^`\s]+)`?", claim.text, flags=re.IGNORECASE)
        if not match:
            return None
        expected = self._parse_numeric(match.group(1))
        if expected is None:
            return self._result(claim, "unclear", "Could not parse the claimed weight decay.", "weight_decay")
        return self._verify_training_value(
            claim,
            flag="--weight-decay",
            param_name="weight_decay",
            expected=expected,
            checker="weight_decay",
            label="Weight decay",
        )

    def _check_warmup_epochs(self, claim: Claim) -> Optional[VerificationResult]:
        match = re.search(r"warmup epochs?(?: followed by cosine decay)?:\s*`?([^`\s]+)`?", claim.text, flags=re.IGNORECASE)
        if not match:
            match = re.search(r"schedule:?\s*`?([^`\s]+)`?\s+warmup epochs", claim.text, flags=re.IGNORECASE)
        if not match:
            return None
        expected = self._parse_numeric(match.group(1))
        if expected is None:
            return self._result(claim, "unclear", "Could not parse the claimed warmup epochs.", "warmup")
        return self._verify_training_value(
            claim,
            flag="--warmup-epochs",
            param_name="warmup_epochs",
            expected=expected,
            checker="warmup",
            label="Warmup epochs",
        )

    def _check_epochs_and_patience_bundle(self, claim: Claim) -> Optional[VerificationResult]:
        lowered = claim.text.lower()
        if "epochs" not in lowered or "patience" not in lowered:
            return None

        epoch_match = re.search(r"(?:maximum(?: training length)?\s*:?\s*|maximum\s+|epochs\s*:?\s*~?)(\d+)", claim.text, flags=re.IGNORECASE)
        patience_match = re.search(r"patience\s*:?\s*~?(\d+)", claim.text, flags=re.IGNORECASE)
        if not epoch_match or not patience_match:
            return None

        epoch_expected = self._parse_numeric(epoch_match.group(1))
        patience_expected = self._parse_numeric(patience_match.group(1))
        if epoch_expected is None or patience_expected is None:
            return None

        epoch_result = self._verify_training_value(
            claim,
            flag="--epochs",
            param_name="epochs",
            expected=epoch_expected,
            checker="epochs_patience",
            label="Epoch count",
        )
        patience_result = self._verify_training_value(
            claim,
            flag="--early-stop-patience",
            param_name="early_stop_patience",
            expected=patience_expected,
            checker="epochs_patience",
            label="Early stopping patience",
        )

        statuses = {epoch_result.status, patience_result.status}
        evidence = epoch_result.evidence + patience_result.evidence

        if statuses == {"supported"}:
            return self._result(
                claim,
                "supported",
                "Found both the claimed epoch count and patience in the training code.",
                "epochs_patience",
                evidence[:4],
            )
        if "contradicted" in statuses:
            summaries = [epoch_result.summary, patience_result.summary]
            return self._result(
                claim,
                "contradicted",
                " ".join(summaries),
                "epochs_patience",
                evidence[:4],
            )
        return self._result(
            claim,
            "unclear",
            f"{epoch_result.summary} {patience_result.summary}",
            "epochs_patience",
            evidence[:4],
        )

    def _check_max_epochs(self, claim: Claim) -> Optional[VerificationResult]:
        match = re.search(
            r"(?:maximum training length|epochs)\s*:?\s*`?~?([^`\s]+)`?|maximum\s+(\d+)\s+epochs",
            claim.text,
            flags=re.IGNORECASE,
        )
        if not match:
            return None
        expected_token = match.group(1) or match.group(2)
        expected = self._parse_numeric(expected_token)
        if expected is None:
            return self._result(claim, "unclear", "Could not parse the claimed epoch count.", "epochs")
        return self._verify_training_value(
            claim,
            flag="--epochs",
            param_name="epochs",
            expected=expected,
            checker="epochs",
            label="Epoch count",
        )

    def _check_patience(self, claim: Claim) -> Optional[VerificationResult]:
        match = re.search(r"(?:early stopping(?: with)? patience|patience)\s*:?\s*`?~?([^`\s,]+)`?", claim.text, flags=re.IGNORECASE)
        if not match:
            return None
        expected = self._parse_numeric(match.group(1))
        if expected is None:
            return self._result(claim, "unclear", "Could not parse the claimed patience.", "patience")
        return self._verify_training_value(
            claim,
            flag="--early-stop-patience",
            param_name="early_stop_patience",
            expected=expected,
            checker="patience",
            label="Early stopping patience",
        )

    def _check_validation_fraction(self, claim: Claim) -> Optional[VerificationResult]:
        lowered = claim.text.lower()
        if "validation split" not in lowered:
            return None

        match = re.search(r"(\d+(?:\.\d+)?%)", claim.text)
        if not match:
            match = re.search(r"validation split:.*?([0-9.eE+-]+)", claim.text, flags=re.IGNORECASE)
        if not match:
            return self._result(
                claim,
                "unclear",
                "Matched a validation split claim but could not parse the numeric fraction.",
                "validation_fraction",
            )

        expected = self._parse_numeric(match.group(1))
        if expected is None:
            return self._result(
                claim,
                "unclear",
                "Could not parse the claimed validation split.",
                "validation_fraction",
            )

        fraction_hits = self.index.find_argument_defaults("--val-fraction", files=[self.root / "train.py"])
        split_hits = self.index.find_argument_defaults("--split-by", files=[self.root / "train.py"])
        evidence = [Evidence(hit.path, hit.line, hit.snippet) for hit in fraction_hits + split_hits]

        if not fraction_hits:
            return self._result(
                claim,
                "unclear",
                "Could not locate the validation fraction default in train.py.",
                "validation_fraction",
                evidence,
            )

        observed_fraction = fraction_hits[0].value
        if not isinstance(observed_fraction, (int, float)):
            return self._result(
                claim,
                "unclear",
                "The validation fraction default exists but is not numeric.",
                "validation_fraction",
                evidence,
            )

        if not self._values_close(expected, float(observed_fraction)):
            return self._result(
                claim,
                "contradicted",
                f"Validation split claims {expected}, but train.py defaults to {observed_fraction}.",
                "validation_fraction",
                evidence,
            )

        if "geometry" in lowered:
            if not split_hits:
                return self._result(
                    claim,
                    "unclear",
                    "Validation fraction matches, but PaperClaims could not find the split strategy.",
                    "validation_fraction",
                    evidence,
                )
            if split_hits[0].value != "geometry":
                return self._result(
                    claim,
                    "contradicted",
                    f"Validation split says geometry-based holdout, but train.py defaults to split-by={split_hits[0].value!r}.",
                    "validation_fraction",
                    evidence,
                )
            return self._result(
                claim,
                "supported",
                "Validation fraction and geometry-based split both match train.py defaults.",
                "validation_fraction",
                evidence,
            )

        return self._result(
            claim,
            "supported",
            f"Validation split matches the train.py default ({observed_fraction}).",
            "validation_fraction",
            evidence,
        )

    def _check_geometry_split(self, claim: Claim) -> Optional[VerificationResult]:
        lowered = claim.text.lower()
        if "geometry-based holdout" not in lowered and "split by geometry" not in lowered:
            return None
        return self._verify_training_value(
            claim,
            flag="--split-by",
            param_name=None,
            expected="geometry",
            checker="geometry_split",
            label="Split strategy",
        )

    def _check_loss(self, claim: Claim) -> Optional[VerificationResult]:
        lowered = claim.text.lower()
        explicit_loss_phrases = (
            lowered.startswith("loss"),
            " loss:" in lowered,
            "mean per-point" in lowered,
            "mean pointwise" in lowered,
            "ordinary mse" in lowered,
            "wake-weighted l1" in lowered,
        )
        if not any(explicit_loss_phrases):
            return None
        if "l2" not in lowered:
            return None

        files = [self.root / "train.py", self.root / "evaluate.py"]
        hits = self.index.find_lines(".norm(dim=-1).mean()", files=files)
        uses = self.index.find_lines("loss = l2_loss", files=[self.root / "train.py"])
        evidence = hits[:2] + uses[:2]
        if evidence:
            return self._result(
                claim,
                "supported",
                "Found mean per-point L2 implementations in training/evaluation code.",
                "loss",
                evidence,
            )
        return self._result(
            claim,
            "unclear",
            "Matched an L2-loss claim but could not find the expected implementation snippets.",
            "loss",
        )

    def _check_no_slip(self, claim: Claim) -> Optional[VerificationResult]:
        lowered = claim.text.lower()
        if "no-slip" not in lowered and "v = 0" not in lowered and "zeroing velocity at airfoil points" not in lowered:
            return None

        files = self._files_for_claim(claim)
        hits = self.index.find_lines(
            r"pred\[batch_idx, :, idx.*\]\s*=\s*0\.0",
            files=files,
            regex=True,
        )
        if hits:
            return self._result(
                claim,
                "supported",
                "Found explicit zeroing of predictions at airfoil indices.",
                "no_slip",
                hits,
            )
        return self._result(
            claim,
            "unclear",
            "Matched a no-slip claim but did not find an explicit zeroing line nearby.",
            "no_slip",
        )

    def _check_architecture_components(self, claim: Claim) -> Optional[VerificationResult]:
        lowered = claim.text.lower()
        files = self._files_for_claim(claim)

        components = [
            (
                ("fourier",),
                "fourier_features",
                "Found Fourier feature encoding helpers and usage in the backbone.",
                [
                    (r"def _fourier", True),
                    (r"pos_feat\s*=\s*_fourier", True),
                ],
            ),
            (
                ("coordinate warp", "monotonic"),
                "coordinate_warp",
                "Found an adaptive coordinate warp with softmax/cumulative monotonic construction.",
                [
                    (r"class AdaptiveCoordinateWarp", True),
                    (r"F\.softmax", True),
                    (r"torch\.cumsum", True),
                ],
            ),
            (
                ("trilinear splatting", "splat"),
                "trilinear_splat",
                "Found a trilinear splat/devoxelize path in the voxel backbone.",
                [
                    (r"def _trilinear_splat", True),
                    (r"scatter_add_", True),
                ],
            ),
            (
                ("u-net", "unet"),
                "unet",
                "Found encoder/decoder skip connections consistent with a 3D U-Net.",
                [
                    (r"class _VoxelUNetSmooth", True),
                    (r"torch\.cat\(\[u2, e2\]", True),
                    (r"torch\.cat\(\[u1, e1\]", True),
                ],
            ),
            (
                ("squeeze-and-excitation", "squeeze-and-excitation", "channel recalibration"),
                "se3d",
                "Found squeeze-and-excitation blocks in the voxel convolution stack.",
                [
                    (r"class SE3D", True),
                    (r"self\.se\s*=\s*SE3D", True),
                ],
            ),
            (
                ("residual mlp", "residual mlp blocks"),
                "residual_mlp",
                "Found residual MLP blocks with skip-add behavior.",
                [
                    (r"class _ResMLP", True),
                    (r"return x \+ self\.net\(x\)", True),
                ],
            ),
            (
                ("boundary-aware", "boundary aware", "refinement head"),
                "boundary_refinement",
                "Found the boundary refinement head and its application before projection.",
                [
                    (r"class BoundaryRefinement", True),
                    (r"self\.bar\s*=\s*BoundaryRefinement", True),
                    (r"h\s*=\s*self\.bar\(h, feat\)", True),
                ],
            ),
        ]

        for keywords, checker, summary, patterns in components:
            if not any(self._claim_contains_keyword(claim.text, keyword) for keyword in keywords):
                continue
            evidence: List[Evidence] = []
            for pattern, use_regex in patterns:
                hits = self.index.find_lines(pattern, files=files, regex=use_regex)
                if not hits:
                    return self._result(
                        claim,
                        "unclear",
                        f"Matched a {checker} claim but only found partial evidence.",
                        checker,
                        evidence,
                    )
                evidence.append(hits[0])
            return self._result(claim, "supported", summary, checker, evidence)

        return None

    def _check_checkpoint_artifacts(self, claim: Claim) -> Optional[VerificationResult]:
        lowered = claim.text.lower()
        markers = ("checkpoint", "checkpoints", "state_dict", "weights", "ckpt")
        if not any(self._claim_contains_keyword(claim.text, marker) for marker in markers):
            return None

        checkpoint_files = self._checkpoint_artifacts_for_claim(claim)
        if not checkpoint_files:
            return self._result(
                claim,
                "unclear",
                "The claim references checkpoint or weight artifacts, but none were found in the provided bundle scope.",
                "checkpoint_artifacts",
            )

        expected_count = self._parse_expected_count(claim.text)
        evidence = self._evidence_from_paths(checkpoint_files)

        if expected_count is not None and expected_count != len(checkpoint_files):
            return self._result(
                claim,
                "contradicted",
                f"The claim suggests {expected_count} checkpoint artifacts, but {len(checkpoint_files)} matching files were found in scope.",
                "checkpoint_artifacts",
                evidence,
            )

        summary = "Found checkpoint/weight artifacts in the provided bundle."
        if expected_count is not None:
            summary = f"Found {expected_count} checkpoint/weight artifacts in the provided bundle."
        return self._result(claim, "supported", summary, "checkpoint_artifacts", evidence)
