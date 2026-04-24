"""PaperClaims: verify paper/process claims against local code and artifacts."""

from .document import extract_claims
from .verifier import PaperClaimsVerifier

__all__ = ["PaperClaimsVerifier", "extract_claims"]
