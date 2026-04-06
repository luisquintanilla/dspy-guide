"""
Signatures with typed fields (Literal, list, dict).

Constrain outputs to specific Python types so you get structured,
predictable data from the LM instead of free-form text.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python cookbook/signature-typed-fields.py

Related doc: docs/04-typed-outputs.md
"""

import os
from typing import Literal

import dspy

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)

# --- Literal: constrained choices ---
print("=== Literal (classification) ===")
classify = dspy.Predict("text -> sentiment: Literal['positive', 'negative', 'neutral']")
result = classify(text="The weather is nice but I have too much work to do.")
print(f"Sentiment: {result.sentiment}")
print(f"Type: {type(result.sentiment)}")

# --- list[str]: multiple items ---
print("\n=== list[str] (keywords) ===")
extract = dspy.Predict("text -> keywords: list[str]")
result = extract(text="Machine learning models can be used for natural language processing, "
                      "computer vision, and speech recognition.")
print(f"Keywords: {result.keywords}")
print(f"Type: {type(result.keywords)}")

# --- float: numeric output ---
print("\n=== float (probability) ===")
estimate = dspy.Predict("question -> probability: float")
result = estimate(question="What is the probability of flipping two heads in a row with a fair coin?")
print(f"Probability: {result.probability}")
print(f"Type: {type(result.probability)}")

# --- bool: yes/no ---
print("\n=== bool (fact check) ===")
check = dspy.Predict("statement -> is_true: bool")
result = check(statement="The Pacific Ocean is the largest ocean on Earth.")
print(f"Is true: {result.is_true}")
print(f"Type: {type(result.is_true)}")

# --- dict: key-value pairs ---
print("\n=== dict (entity extraction) ===")
extract_entities = dspy.Predict("text -> entities: dict[str, str]")
result = extract_entities(text="Satya Nadella leads Microsoft from their Redmond headquarters.")
print(f"Entities: {result.entities}")
print(f"Type: {type(result.entities)}")

# --- Class-based with mixed types ---
print("\n=== Class-based with mixed types ===")


class AnalyzeArticle(dspy.Signature):
    """Analyze a news article."""

    article: str = dspy.InputField()
    topic: str = dspy.OutputField()
    tone: Literal["informative", "opinion", "sensational"] = dspy.OutputField()
    key_facts: list[str] = dspy.OutputField(desc="3-5 key facts from the article")
    word_count_estimate: int = dspy.OutputField()


analyzer = dspy.Predict(AnalyzeArticle)
result = analyzer(article="NASA's Perseverance rover has discovered organic molecules on Mars, "
                          "raising new questions about the possibility of ancient life. Scientists "
                          "say the finding, while not proof of life, is a significant step forward "
                          "in understanding the planet's history.")
print(f"Topic: {result.topic}")
print(f"Tone: {result.tone}")
print(f"Key facts: {result.key_facts}")
print(f"Word count: {result.word_count_estimate}")
