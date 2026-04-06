"""
Basic Predict usage.

dspy.Predict is the simplest module: give it a signature, call it with inputs,
get structured outputs back. No reasoning, no tools — just a clean LM call.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python cookbook/predict-basic.py

Related doc: docs/03-predict-module.md
"""

import os

import dspy

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)

# --- Basic usage with inline signature ---
print("=== Basic Q&A ===")
qa = dspy.Predict("question -> answer")
result = qa(question="What causes rainbows?")
print(f"Answer: {result.answer}")

# --- Access the Prediction object ---
print("\n=== Prediction object ===")
print(f"Type: {type(result)}")
print(f"Fields: {result.keys()}")
print(f"As dict: {result.toDict()}")

# --- Multiple outputs ---
print("\n=== Multiple outputs ===")
analyzer = dspy.Predict("text -> topic, audience, tone")
result = analyzer(text="Once upon a time, in a land far away, there lived a brave little mouse "
                       "who dreamed of seeing the ocean.")
print(f"Topic: {result.topic}")
print(f"Audience: {result.audience}")
print(f"Tone: {result.tone}")

# --- With class-based signature ---
print("\n=== Class-based signature ===")


class Translate(dspy.Signature):
    """Translate the text to the specified language."""

    text: str = dspy.InputField()
    target_language: str = dspy.InputField()
    translation: str = dspy.OutputField()
    is_idiomatic: str = dspy.OutputField(desc="Whether the translation uses natural idioms: yes or no")


translator = dspy.Predict(Translate)
result = translator(text="It's raining cats and dogs.", target_language="French")
print(f"Translation: {result.translation}")
print(f"Idiomatic: {result.is_idiomatic}")
