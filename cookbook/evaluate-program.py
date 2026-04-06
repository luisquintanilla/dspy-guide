"""
Run dspy.Evaluate.

Evaluate a program on a dataset with a metric function.
Shows overall score and per-example results.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python cookbook/evaluate-program.py

Related doc: docs/09-evaluation.md
"""

import os

import dspy

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)

# --- Dataset ---
devset = [
    dspy.Example(question="What is 2+2?", answer="4").with_inputs("question"),
    dspy.Example(question="What is 3*5?", answer="15").with_inputs("question"),
    dspy.Example(question="Capital of France?", answer="Paris").with_inputs("question"),
    dspy.Example(question="Capital of Japan?", answer="Tokyo").with_inputs("question"),
    dspy.Example(question="Largest planet?", answer="Jupiter").with_inputs("question"),
    dspy.Example(question="Boiling point of water in Celsius?", answer="100").with_inputs("question"),
]

# --- Metric ---
def answer_contained(example, prediction, trace=None):
    return example.answer.lower() in prediction.answer.lower()

# --- Program ---
program = dspy.Predict("question -> answer")

# --- Evaluate ---
print("=== Running dspy.Evaluate ===\n")
evaluator = dspy.Evaluate(
    devset=devset,
    metric=answer_contained,
    num_threads=2,
    display_progress=True,
)

result = evaluator(program)

# --- Results ---
print(f"\nOverall score: {result.score}%")
print(f"\nPer-example results:")
for example, prediction, score in result.results:
    status = "✓" if score else "✗"
    print(f"  {status} Q: {example.question:40s} → {prediction.answer:20s} (expected: {example.answer})")
