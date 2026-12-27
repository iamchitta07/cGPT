"""LLM answer generation and RAG context preparation utilities."""

from cgpt.generation.citations import build_source_mapping, validate_answer_citations
from cgpt.generation.client import generate_rag_answer
from cgpt.generation.context import (
  deduplicate_chunks, format_context, limit_context,
  normalize_retrieved_chunks, truncate_chunk,
)
from cgpt.generation.pipeline import cgpt_rag, handle_empty_retrieval
from cgpt.generation.prompts import SYSTEM_PROMPT

__all__ = [
  "SYSTEM_PROMPT", "build_source_mapping", "cgpt_rag",
  "deduplicate_chunks", "format_context", "generate_rag_answer",
  "handle_empty_retrieval", "limit_context", "normalize_retrieved_chunks",
  "truncate_chunk", "validate_answer_citations",
]
