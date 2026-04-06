"""
Call the language model directly (without DSPy modules).

Sometimes you just want to send a raw prompt. DSPy's LM object
supports direct calls with strings or chat messages. Useful for
quick tests before building a full module.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python cookbook/call-lm-directly.py

Related doc: docs/01-language-models.md
"""

import os

import dspy

lm = dspy.LM(
    "openai/gpt-4o-mini",
    api_base="https://models.github.ai/inference/v1",
    api_key=os.environ["GITHUB_TOKEN"],
)
dspy.configure(lm=lm)

# --- Method 1: Call with a simple string ---
print("=== Simple string call ===")
response = lm("What is the speed of light?")
print(f"Response: {response}")
# Response is always a list of strings: ['The speed of light is...']

# --- Method 2: Call with chat messages (OpenAI format) ---
print("\n=== Chat messages call ===")
response = lm(messages=[
    {"role": "system", "content": "You answer in exactly one sentence."},
    {"role": "user", "content": "What is the speed of light?"},
])
print(f"Response: {response}")

# --- Method 3: Call with temperature for creative output ---
print("\n=== With temperature ===")
response = lm(
    "Write a one-line poem about the moon.",
    temperature=0.9,
)
print(f"Response: {response}")

# Note: Direct LM calls are fine for testing, but idiomatic DSPy uses
# modules (dspy.Predict, dspy.ChainOfThought, etc.) for structured
# inputs/outputs, composability, and optimizability.
