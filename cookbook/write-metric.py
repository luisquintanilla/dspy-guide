"""
Write metric functions.

Metrics tell DSPy how good a prediction is. They're used by
dspy.Evaluate and by optimizers.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python cookbook/write-metric.py

Related doc: docs/09-evaluation.md
"""

import os

import dspy

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)


# --- Metric signature ---
# def metric(example, prediction, trace=None) -> bool | float


# --- 1. Exact match ---
def exact_match(example, prediction, trace=None):
    return prediction.answer.strip().lower() == example.answer.strip().lower()


# --- 2. Substring containment ---
def answer_contained(example, prediction, trace=None):
    return example.answer.lower() in prediction.answer.lower()


# --- 3. Keyword coverage (float score) ---
def keyword_coverage(example, prediction, trace=None):
    expected = set(example.answer.lower().split())
    predicted = set(prediction.answer.lower().split())
    if not expected:
        return 0.0
    return len(expected & predicted) / len(expected)


# --- 4. Multi-condition ---
def correct_and_concise(example, prediction, trace=None):
    is_correct = example.answer.lower() in prediction.answer.lower()
    is_concise = len(prediction.answer.split()) < 50
    return is_correct and is_concise


# --- 5. LM-as-judge ---
judge = dspy.Predict("expected_answer, predicted_answer -> is_correct: bool")


def lm_judge(example, prediction, trace=None):
    result = judge(
        expected_answer=example.answer,
        predicted_answer=prediction.answer,
    )
    return result.is_correct


# --- Demo: apply each metric to a test case ---
print("=== Metric comparison ===")

example = dspy.Example(
    question="What is the capital of France?",
    answer="Paris",
).with_inputs("question")

# Simulate different predictions
predictions = [
    dspy.Prediction(answer="Paris"),
    dspy.Prediction(answer="The capital of France is Paris."),
    dspy.Prediction(answer="London"),
    dspy.Prediction(answer="paris"),
]

metrics = {
    "exact_match": exact_match,
    "answer_contained": answer_contained,
    "keyword_coverage": keyword_coverage,
    "correct_and_concise": correct_and_concise,
}

print(f"Expected answer: '{example.answer}'\n")
for pred in predictions:
    print(f"  Predicted: '{pred.answer}'")
    for name, metric_fn in metrics.items():
        score = metric_fn(example, pred)
        print(f"    {name:25s} → {score}")
    print()
