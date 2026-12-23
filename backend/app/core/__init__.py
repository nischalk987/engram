"""Core ENGRAM memory engines."""

from .association import AssociationEngine, AssociationError
from .consolidation_jobs import (ConsolidationAuditSink, InMemoryConsolidationAuditSink, JsonlConsolidationAuditSink, ConsolidationJobAlreadyRunning, ConsolidationJobConfig, ConsolidationJobError, ConsolidationJobRun, ConsolidationJobWorker)
from .consolidation_discovery import (ConsolidationCandidate, ConsolidationDiscoveryConfig, ConsolidationDiscoveryError, SimilarityEvidence, SimilarityProvider, discover_consolidation_candidates)
from .confidence import ConfidenceError, ConfidencePolicy, MemoryConfidence, evaluate_confidence
from .contradictions import ContradictionAssessment, ContradictionComparator
from .consolidation import (ConsolidationEngine, ConsolidationError, ConsolidationPolicy, ConsolidationPolicyInterface, ConsolidationResult, Scheduler)
from .consolidation_evaluation import (ConsolidationQualityResult, FactPreservationResult, evaluate_consolidation, evaluate_dataset, evaluate_stored_consolidation, fact_preservation)
from .encoding import EncodingError, encode_text, normalize_text
from .embedding import (EmbeddingProvider, EmbeddingProviderError, HashEmbeddingProvider,
                        SentenceTransformerEmbeddingProvider, create_embedding_provider)
from .evaluation import EvaluationEngine, EvaluationError, EvaluationResult
from .forgetting import ForgettingEngine, ForgettingError
from .lifecycle import (LifecycleError, LifecycleEvent, LifecycleManager, LifecycleRecord, LifecycleState, RetentionPolicy)
from .knowledge_graph import KnowledgeGraph, KnowledgeGraphError
from .memory_system import (HybridRetrievalResult, MemoryRelationship, MemoryRetrievalResult,
                            MemorySystem, MemorySystemError, StoredMemory, TemporalResolution)
from .retrieval import RetrievalEngine, RetrievalError, RetrievalResult
from .transfer import (ImportResult, MemoryTransferError, export_memory_data,
                       export_memory_json, import_memory_data)

__all__ = [
    "AssociationEngine", "AssociationError",
    "ConsolidationAuditSink", "InMemoryConsolidationAuditSink", "JsonlConsolidationAuditSink",
    "ConsolidationJobAlreadyRunning", "ConsolidationJobConfig", "ConsolidationJobError", "ConsolidationJobRun", "ConsolidationJobWorker",
    "ConsolidationCandidate", "ConsolidationDiscoveryConfig", "ConsolidationDiscoveryError", "SimilarityEvidence", "SimilarityProvider", "discover_consolidation_candidates",
    "ConfidenceError", "ConfidencePolicy", "MemoryConfidence", "evaluate_confidence",
    "ContradictionAssessment", "ContradictionComparator",
    "ConsolidationEngine", "ConsolidationError", "ConsolidationPolicy", "ConsolidationPolicyInterface", "ConsolidationResult", "Scheduler",
    "ConsolidationQualityResult", "FactPreservationResult", "evaluate_consolidation", "evaluate_dataset", "evaluate_stored_consolidation", "fact_preservation",
    "EncodingError", "EmbeddingProvider", "EmbeddingProviderError", "HashEmbeddingProvider",
    "SentenceTransformerEmbeddingProvider", "create_embedding_provider",
    "EvaluationEngine", "EvaluationError", "EvaluationResult",
    "ForgettingEngine", "ForgettingError",
    "LifecycleError", "LifecycleEvent", "LifecycleManager", "LifecycleRecord", "LifecycleState", "RetentionPolicy",
    "KnowledgeGraph", "KnowledgeGraphError",
    "HybridRetrievalResult", "MemoryRelationship", "MemoryRetrievalResult", "MemorySystem", "MemorySystemError",
    "RetrievalEngine", "RetrievalError", "RetrievalResult", "StoredMemory", "TemporalResolution",
    "ImportResult", "MemoryTransferError", "export_memory_data", "export_memory_json", "import_memory_data",
    "encode_text", "normalize_text",
]