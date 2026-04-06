"""
Caching patterns.

DSPy caches LM calls automatically. This recipe shows how to
control, inspect, and clear the cache.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python cookbook/caching.py

Related doc: docs/13-advanced-patterns.md
"""

import os

import dspy

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)

# --- Caching is ON by default ---
print("=== Automatic caching ===")

qa = dspy.Predict("question -> answer")

# First call — hits the API
result1 = qa(question="What is the capital of France?")
print(f"First call:  {result1.answer}")

# Second call with same input — returns cached response (instant)
result2 = qa(question="What is the capital of France?")
print(f"Second call: {result2.answer} (from cache — no API call)")


# --- Disable caching for a specific LM ---
print("\n=== Disable caching per LM ===")
uncached_lm = dspy.LM("openai/gpt-4o-mini",
                       api_base="https://models.github.ai/inference/v1",
                       api_key=os.environ["GITHUB_TOKEN"],
                       cache=False)

with dspy.context(lm=uncached_lm):
    result = qa(question="What is the capital of France?")
    print(f"Uncached call: {result.answer} (always hits API)")


# --- Reset memory cache ---
print("\n=== Reset memory cache ===")
dspy.cache.reset_memory_cache()
print("Memory cache cleared. Next call will check disk cache or hit API.")


# --- Cache location ---
print("\n=== Cache info ===")
print(f"Default cache directory: ~/.dspy_cache/")
print("Set DSPY_CACHEDIR env var to change location.")
print("Set DSPY_CACHE_LIMIT env var to change size limit (bytes).")
