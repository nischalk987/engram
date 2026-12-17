"""Core ENGRAM memory engines."""

from .association import AssociationEngine, AssociationError
from .consolidation import ConsolidationEngine, ConsolidationError, ConsolidationResult
from .encoding import EncodingError, encode_text, normalize_text
from .forgetting import ForgettingEngine, ForgettingError
from .retrieval import RetrievalEngine, RetrievalError, RetrievalResult

__all__ = [
    "AssociationEngine",
    "AssociationError",
    "ConsolidationEngine",
    "ConsolidationError",
    "ConsolidationResult",
    "EncodingError",
    "ForgettingEngine",
    "ForgettingError",
    "RetrievalEngine",
    "RetrievalError",
    "RetrievalResult",
    "encode_text",
    "normalize_text",
]
