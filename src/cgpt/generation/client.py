"""Ollama-backed answer generation."""

from typing import Any, Mapping

from cgpt.generation.prompts import SYSTEM_PROMPT

DEFAULT_LLM_CONFIG: dict[str, Any] = {
  "model": "gemma4:e4b",
  "temperature": 0.1,
  "num_predict": 800,
}


def generate_rag_answer(
  query: str,
  context: str,
  llm_config: Mapping[str, Any] | None = None,
  system_prompt: str = SYSTEM_PROMPT,
) -> str:
  """Generate an answer using Ollama and the supplied syllabus context.

  Args:
    query: User's academic question.
    context: Formatted retrieved syllabus context.
    llm_config: Mapping containing ``model``, ``temperature``, and
        ``num_predict``. Defaults to ``DEFAULT_LLM_CONFIG``.
    system_prompt: System-level grounding and citation instructions.

  Returns:
    Generated answer text.

  Raises:
    TypeError: If arguments or configuration values have invalid types.
    ValueError: If required strings or configuration values are invalid.
    ImportError: If the ``ollama`` package is unavailable.
  """
  if not isinstance(query, str):
    raise TypeError("query must be a string.")
  if not query.strip():
    raise ValueError("query cannot be empty.")
  if not isinstance(context, str):
    raise TypeError("context must be a string.")
  if not context.strip():
    raise ValueError("context cannot be empty.")
  if not isinstance(system_prompt, str) or not system_prompt.strip():
    raise TypeError("system_prompt must be a non-empty string.")

  config = dict(DEFAULT_LLM_CONFIG if llm_config is None else llm_config)
  if not isinstance(config.get("model"), str) or not config["model"].strip():
    raise TypeError("llm_config['model'] must be a non-empty string.")

  temperature = config.get("temperature")
  if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
    raise TypeError("llm_config['temperature'] must be numeric.")

  if not 0.0 <= float(temperature) <= 2.0:
    raise ValueError("llm_config['temperature'] must be between 0.0 and 2.0.")

  num_predict = config.get("num_predict")
  if isinstance(num_predict, bool) or not isinstance(num_predict, int):
    raise TypeError("llm_config['num_predict'] must be an integer.")

  if num_predict <= 0:
    raise ValueError("llm_config['num_predict'] must be greater than zero.")

  try:
    import ollama
  except ImportError as exc:
    raise ImportError("Install the 'ollama' package to generate RAG answers.") from exc

  response = ollama.chat(
    model=config["model"],
    messages=[
      {"role": "system", "content": system_prompt},
      {
        "role": "user",
        "content": (
          f"Question:\n{query}\n\n"
          f"Retrieved Syllabus Context:\n{context}\n\n"
          "Answer the question using only the supplied context. "
          "Include source citations where applicable."
        ),
      },
    ],
    options={
      "temperature": float(temperature),
      "num_predict": num_predict,
    },
  )

  try:
    content = response.message.content
  except AttributeError as exc:
    raise TypeError("Ollama returned a response with an unexpected structure.") from exc

  if not isinstance(content, str):
    raise TypeError("Ollama response message content must be a string.")
  return content
