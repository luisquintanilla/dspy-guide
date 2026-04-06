"""
Class-based signatures with fields and descriptions.

More control than inline signatures: add docstrings, field descriptions, and types.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python cookbook/signature-class-based.py

Related doc: docs/02-signatures.md
"""

import os

import dspy

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)


# --- Basic class-based signature ---
class Summarize(dspy.Signature):
    """Summarize the given text in exactly two sentences."""

    text: str = dspy.InputField()
    summary: str = dspy.OutputField()


print("=== Summarize ===")
summarizer = dspy.Predict(Summarize)
result = summarizer(text="The Apollo 11 mission, launched on July 16, 1969, was the first "
                         "spaceflight that landed humans on the Moon. Commander Neil Armstrong "
                         "and lunar module pilot Buzz Aldrin landed the Apollo Lunar Module Eagle "
                         "on July 20, 1969. Armstrong became the first person to step onto the "
                         "lunar surface six hours and 39 minutes later.")
print(f"Summary: {result.summary}")


# --- With field descriptions ---
class ExtractRecipe(dspy.Signature):
    """Extract recipe information from the given text."""

    text: str = dspy.InputField(desc="Text describing a recipe or cooking instructions")
    dish_name: str = dspy.OutputField(desc="Name of the dish")
    cook_time: str = dspy.OutputField(desc="Estimated cooking time")
    difficulty: str = dspy.OutputField(desc="easy, medium, or hard")


print("\n=== Extract Recipe ===")
extractor = dspy.Predict(ExtractRecipe)
result = extractor(text="To make a classic French omelette, whisk 3 eggs with salt and pepper. "
                        "Heat butter in a non-stick pan over medium heat. Pour in the eggs and "
                        "gently stir with a spatula. The whole process takes about 3 minutes. "
                        "It looks simple but requires practice to get the creamy texture right.")
print(f"Dish: {result.dish_name}")
print(f"Cook time: {result.cook_time}")
print(f"Difficulty: {result.difficulty}")


# --- Reusable across modules ---
class QA(dspy.Signature):
    """Answer the question based on the given context."""

    context: str = dspy.InputField(desc="Relevant background information")
    question: str = dspy.InputField()
    answer: str = dspy.OutputField()


print("\n=== Reuse with different modules ===")
simple = dspy.Predict(QA)
reasoning = dspy.ChainOfThought(QA)

ctx = "The speed of light in a vacuum is approximately 299,792,458 meters per second."
q = "How far does light travel in one nanosecond?"

print(f"Predict:        {simple(context=ctx, question=q).answer}")
print(f"ChainOfThought: {reasoning(context=ctx, question=q).answer}")
