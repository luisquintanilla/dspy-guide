"""
Configure DSPy with a local Ollama model.

Ollama runs language models locally on your machine — no API keys,
no internet, no costs. Great for offline development and privacy.

Setup:
    1. Install Ollama: https://ollama.ai/download
    2. Pull a model:   ollama pull llama3.2:3b
    3. Run:            uv run python cookbook/configure-local-ollama.py

Related doc: docs/01-language-models.md
"""

import dspy

# Create the language model client.
# Ollama runs a local OpenAI-compatible server on port 11434.
lm = dspy.LM(
    "ollama_chat/llama3.2:3b",
    api_base="http://localhost:11434",
    api_key="",  # Ollama doesn't require a key
)

# Set it as the global default.
dspy.configure(lm=lm)

# Verify it works.
qa = dspy.Predict("question -> answer")
result = qa(question="What is the largest planet in our solar system?")

print(f"Answer: {result.answer}")

# Note: Local models are smaller and may give less detailed answers
# than cloud models. This is expected.
