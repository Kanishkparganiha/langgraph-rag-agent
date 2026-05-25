"""Shared state that flows through every node in the LangGraph."""

from typing import List, Optional
from typing_extensions import TypedDict
from langchain_core.documents import Document


class RAGState(TypedDict):
    """Single source of truth passed between all graph nodes."""

    # Input
    query: str

    # Set by query_classifier
    query_type: str          # "text" | "image" | "hybrid"

    # Set by retrievers / merge_docs
    retrieved_docs: List[Document]

    # Set by relevance_grader
    relevance: str           # "yes" | "no"
    attempt: int             # incremented each grader pass

    # Set by generator / fallback
    answer: str
    sources: List[str]

    # Set by benchmark_logger
    start_time: float
    latency_ms: float
