"""
Inline string signatures.

The fastest way to define a DSPy task: a string with '->' separating inputs from outputs.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python cookbook/signature-inline.py

Related doc: docs/02-signatures.md
"""

import os

import dspy

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)

# --- Single input, single output ---
print("=== Question → Answer ===")
qa = dspy.Predict("question -> answer")
result = qa(question="What is the chemical formula for water?")
print(f"Answer: {result.answer}")

# --- Multiple inputs ---
print("\n=== Text + Language → Translation ===")
translate = dspy.Predict("text, language -> translation")
result = translate(text="Good morning!", language="Japanese")
print(f"Translation: {result.translation}")

# --- Multiple outputs ---
print("\n=== Text → Summary + Keywords ===")
analyze = dspy.Predict("text -> summary, keywords")
result = analyze(text="Python is a high-level programming language known for its readability. "
                      "It supports multiple paradigms including procedural, object-oriented, "
                      "and functional programming.")
print(f"Summary: {result.summary}")
print(f"Keywords: {result.keywords}")

# --- Descriptive field names guide the LM ---
print("\n=== Descriptive field names ===")
precise = dspy.Predict("long_article -> one_sentence_summary")
result = precise(long_article="The James Webb Space Telescope (JWST) has captured unprecedented "
                              "images of distant galaxies, revealing details about the early "
                              "universe that were previously invisible to astronomers.")
print(f"One sentence: {result.one_sentence_summary}")
