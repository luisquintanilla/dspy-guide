"""
InputField and OutputField with desc= for guiding the LM.

Field descriptions give the LM extra context about what each field means,
leading to more accurate and consistent outputs.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python cookbook/signature-field-descriptions.py

Related doc: docs/02-signatures.md
"""

import os

import dspy

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)


# --- Without descriptions: ambiguous ---
class VagueExtract(dspy.Signature):
    """Extract information from the text."""

    text: str = dspy.InputField()
    score: str = dspy.OutputField()  # Score of what? Out of what?
    label: str = dspy.OutputField()  # What kind of label?


# --- With descriptions: precise ---
class PreciseExtract(dspy.Signature):
    """Evaluate the quality of a product review."""

    text: str = dspy.InputField(desc="A product review written by a customer")
    score: int = dspy.OutputField(desc="Quality score from 1 (poor review) to 5 (excellent review)")
    label: str = dspy.OutputField(desc="One of: 'helpful', 'unhelpful', 'spam'")
    reasoning: str = dspy.OutputField(desc="Brief explanation of why this score was given")


print("=== With field descriptions ===")
evaluator = dspy.Predict(PreciseExtract)
result = evaluator(text="I bought this blender 3 months ago and it still works perfectly! "
                        "The motor is powerful enough for ice and frozen fruit. Only downside "
                        "is it's a bit loud. Would definitely recommend for the price.")
print(f"Score: {result.score}")
print(f"Label: {result.label}")
print(f"Reasoning: {result.reasoning}")


# --- Descriptions for disambiguation ---
class CompareTexts(dspy.Signature):
    """Compare two texts and analyze their relationship."""

    text_a: str = dspy.InputField(desc="The first text (reference)")
    text_b: str = dspy.InputField(desc="The second text (to compare against the reference)")
    similarity: str = dspy.OutputField(desc="How similar the texts are: 'identical', 'similar', 'different', 'unrelated'")
    differences: str = dspy.OutputField(desc="Key differences between the two texts")


print("\n=== Comparing texts ===")
compare = dspy.Predict(CompareTexts)
result = compare(
    text_a="The cat sat on the mat.",
    text_b="A feline rested upon the rug.",
)
print(f"Similarity: {result.similarity}")
print(f"Differences: {result.differences}")
