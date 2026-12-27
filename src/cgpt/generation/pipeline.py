"""End-to-end RAG answer orchestration."""

from collections.abc import Callable, Mapping
from typing import Any

from cgpt.generation.citations import build_source_mapping, validate_answer_citations
from cgpt.generation.client import DEFAULT_LLM_CONFIG, generate_rag_answer
from cgpt.generation.context import (
  deduplicate_chunks, format_context, limit_context, normalize_retrieved_chunks,
)


def handle_empty_retrieval(results: list[Any]) -> str | None:
  """Return a user-facing fallback message when retrieval returns no results."""
  if not isinstance(results, list):
    raise TypeError("results must be a list.")
  if not results:
    return "I couldn't find relevant information in the available institute syllabus."

  return None


def cgpt_rag(
  query: str,
  retrieve_fn: Callable[[str], list[dict[str, Any]]],
  llm_config: Mapping[str, Any] | None = None,
  *,
  max_chunk_chars: int = 2500,
  max_context_chars: int = 12000,
) -> dict[str, Any]:
  """Run retrieval, context preparation, answer generation, and citation checks.

  Args:
    query: User's academic question.
    retrieve_fn: Callable that accepts the query and returns retrieval records.
    llm_config: Ollama model configuration.
    max_chunk_chars: Maximum characters retained from each chunk.
    max_context_chars: Total context character budget.

  Returns:
    Dictionary containing the query, answer, source mapping, citation
    validation, retrieved count, and model name.

  Raises:
    TypeError: If arguments or retrieval results have invalid types.
    ValueError: If the query or context limits are invalid.
  """
  if not isinstance(query, str):
    raise TypeError("query must be a string.")
  if not query.strip():
    raise ValueError("query cannot be empty.")
  if not callable(retrieve_fn):
    raise TypeError("retrieve_fn must be callable.")

  config = dict(DEFAULT_LLM_CONFIG if llm_config is None else llm_config)
  model = config.get("model")
  if not isinstance(model, str) or not model.strip():
    raise TypeError("llm_config['model'] must be a non-empty string.")

  retrieved_results = retrieve_fn(query)
  if not isinstance(retrieved_results, list):
    raise TypeError("retrieve_fn must return a list.")

  empty_message = handle_empty_retrieval(retrieved_results)
  if empty_message:
    return {
      "query": query, "answer": empty_message, "sources": {},
      "retrieved_count": 0, "model": model,
    }

  normalized_chunks = normalize_retrieved_chunks(retrieved_results)
  unique_chunks = deduplicate_chunks(normalized_chunks)
  limited_chunks = limit_context(
    unique_chunks,
    max_chunk_chars=max_chunk_chars,
    max_context_chars=max_context_chars,
  )
  if not limited_chunks:
    return {
      "query": query,
      "answer": "I couldn't prepare sufficient syllabus context to answer this question.",
      "sources": {},
      "retrieved_count": 0,
      "model": model,
    }

  context = format_context(limited_chunks)
  source_mapping = build_source_mapping(limited_chunks)
  answer = generate_rag_answer(
    query=query,
    context=context,
    llm_config=config,
  )
  citation_validation = validate_answer_citations(answer, source_mapping)
  return {
    "query": query,
    "answer": answer,
    "sources": source_mapping,
    "citation_validation": citation_validation,
    "retrieved_count": len(limited_chunks),
    "model": model,
  }
