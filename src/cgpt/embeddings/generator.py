"""Generate and validate dense embeddings with Ollama."""

from collections.abc import Sequence
from typing import Any

DEFAULT_EMBEDDING_MODEL = "bge-m3:latest"
DEFAULT_VECTOR_SIZE = 1024


def _validate_text(value: str, name: str = "text") -> None:
	"""Raise TypeError/ValueError unless *value* is a non-empty string."""
	if not isinstance(value, str):
		raise TypeError(f"{name} must be str, got {type(value).__name__}.")
	
	if not value.strip():
		raise ValueError(f"{name} must not be empty.")


def validate_embeddings(embeddings: Sequence[Sequence[float]], expected_count: int | None = None, vector_size: int = DEFAULT_VECTOR_SIZE) -> list[list[float]]:
	"""Validate embedding count, dimensions, and numeric values; return plain lists."""
	if isinstance(embeddings, (str, bytes)) or not isinstance(embeddings, Sequence):
		raise TypeError("embeddings must be a sequence of embedding vectors.")
	
	if expected_count is not None and (not isinstance(expected_count, int) or expected_count < 0):
		raise ValueError("expected_count must be a non-negative int or None.")
	
	if not isinstance(vector_size, int) or vector_size <= 0:
		raise ValueError("vector_size must be a positive int.")
	
	result: list[list[float]] = []
	for index, vector in enumerate(embeddings):
		if isinstance(vector, (str, bytes)) or not isinstance(vector, Sequence):
			raise TypeError(f"Embedding at index {index} must be a sequence.")
	
		if len(vector) != vector_size:
			raise ValueError(f"Embedding at index {index} has {len(vector)} dimensions; expected {vector_size}.")
	
		converted: list[float] = []
		for value in vector:
			if isinstance(value, bool) or not isinstance(value, (int, float)):
				raise TypeError(f"Embedding values must be numeric; got {type(value).__name__}.")
			converted.append(float(value))
		result.append(converted)
	
	if expected_count is not None and len(result) != expected_count:
		raise ValueError(f"Received {len(result)} embeddings; expected {expected_count}.")
	
	return result


def embed_text(text: str, model: str = DEFAULT_EMBEDDING_MODEL, *, vector_size: int = DEFAULT_VECTOR_SIZE, client: Any | None = None) -> list[float]:
	"""Create one embedding for a non-empty text using the Ollama Python client."""
	_validate_text(text)
	_validate_text(model, "model")
	
	if not isinstance(vector_size, int) or vector_size <= 0:
		raise ValueError("vector_size must be a positive int.")
	
	if client is None:
		try:
			import ollama as client
		except ImportError as exc:
			raise ImportError("Install the 'ollama' package to generate embeddings.") from exc
	
	response = client.embed(model=model, input=text)
	vectors = validate_embeddings(response.embeddings, expected_count=1, vector_size=vector_size)
	
	return vectors[0]


def embed_texts(texts: Sequence[str], model: str = DEFAULT_EMBEDDING_MODEL, *, batch_size: int = 16, vector_size: int = DEFAULT_VECTOR_SIZE, client: Any | None = None) -> list[list[float]]:
	"""Embed texts in batches, validating every returned vector and preserving order."""
	if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
		raise TypeError("texts must be a sequence of strings, not a single string.")
	
	if not isinstance(batch_size, int) or batch_size <= 0:
		raise ValueError("batch_size must be a positive int.")
	_validate_text(model, "model")
	
	for index, text in enumerate(texts):
		_validate_text(text, f"texts[{index}]")
	
	if not texts:
		return []
	
	if client is None:
		try:
			import ollama as client
		except ImportError as exc:
			raise ImportError("Install the 'ollama' package to generate embeddings.") from exc

	all_vectors: list[list[float]] = []
	for start in range(0, len(texts), batch_size):
		batch = texts[start : start + batch_size]
		response = client.embed(model=model, input=list(batch))
		all_vectors.extend(validate_embeddings(response.embeddings, expected_count=len(batch), vector_size=vector_size))
		print(f"Processed {min(start + len(batch), len(texts))}/{len(texts)} texts")
	
	return all_vectors


def embed_chunks(chunks: Sequence[Any], model: str = DEFAULT_EMBEDDING_MODEL, *, batch_size: int = 16, vector_size: int = DEFAULT_VECTOR_SIZE, client: Any | None = None) -> list[list[float]]:
	"""Embed objects exposing a non-empty string ``text`` attribute."""
	if isinstance(chunks, (str, bytes)) or not isinstance(chunks, Sequence):
		raise TypeError("chunks must be a sequence of chunk objects.")
	
	texts: list[str] = []
	for index, chunk in enumerate(chunks):
		text = getattr(chunk, "text", None)
		_validate_text(str(text), f"chunks[{index}].text")
		texts.append(str(text))
	
	return embed_texts(texts, model, batch_size=batch_size, vector_size=vector_size, client=client)
