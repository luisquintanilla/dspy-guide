"""
Configure DSPy with GitHub Models (free).

GitHub Models provides free access to OpenAI models via an OpenAI-compatible API.
All you need is a GitHub account and a personal access token.

Setup:
    1. Create a token at https://github.com/settings/tokens
    2. Set it: export GITHUB_TOKEN="your-token-here"
    3. Run:   uv run python cookbook/configure-github-models.py

Related doc: docs/01-language-models.md
"""

import os

import dspy

# Create the language model client.
# GitHub Models uses an OpenAI-compatible endpoint.
lm = dspy.LM(
    "openai/gpt-4o-mini",
    api_base="https://models.github.ai/inference/v1",
    api_key=os.environ["GITHUB_TOKEN"],
)

# Set it as the global default — all DSPy modules will use this LM.
dspy.configure(lm=lm)

# Verify it works with a simple call.
qa = dspy.Predict("question -> answer")
result = qa(question="What is the largest planet in our solar system?")

print(f"Answer: {result.answer}")

# Expected output:
# Answer: Jupiter
