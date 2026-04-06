"""
OptimizedRAGPipeline — evaluate.py

Compare the baseline and optimized RAG pipelines.

Usage:
    export GITHUB_TOKEN="your-token-here"
    uv run python examples/OptimizedRAGPipeline/evaluate.py
"""

import os
import sys

import dspy

sys.path.insert(0, os.path.dirname(__file__))
from metrics import answer_correctness, combined_metric
from pipeline import RAGPipeline

# --- Configure ---
lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)

# --- Dev set (separate from training data!) ---
devset = [
    dspy.Example(question="When was Python first released?", answer="1991"),
    dspy.Example(question="How many spaces does PEP 8 recommend?", answer="4"),
    dspy.Example(question="How many packages are on PyPI?", answer="400,000"),
    dspy.Example(question="What limits multi-threaded performance in Python?", answer="GIL"),
    dspy.Example(question="What philosophy does Django follow?", answer="batteries included"),
    dspy.Example(question="What did Python 3 break?", answer="backward-compatible"),
]
devset = [ex.with_inputs("question") for ex in devset]

# --- Evaluate baseline ---
print("=" * 60)
print("Evaluating BASELINE pipeline")
print("=" * 60)

baseline = RAGPipeline(k=5)
evaluator = dspy.Evaluate(
    devset=devset,
    metric=combined_metric,
    num_threads=2,
    display_progress=True,
)
baseline_result = evaluator(baseline)
print(f"Baseline score: {baseline_result.score}%\n")

# --- Evaluate optimized (if available) ---
optimized_path = os.path.join(os.path.dirname(__file__), "optimized_rag.json")
if os.path.exists(optimized_path):
    print("=" * 60)
    print("Evaluating OPTIMIZED pipeline")
    print("=" * 60)

    optimized = RAGPipeline(k=5)
    optimized.load(optimized_path)
    optimized_result = evaluator(optimized)
    print(f"Optimized score: {optimized_result.score}%\n")

    print("=" * 60)
    print("COMPARISON")
    print("=" * 60)
    print(f"  Baseline:  {baseline_result.score}%")
    print(f"  Optimized: {optimized_result.score}%")
    delta = optimized_result.score - baseline_result.score
    print(f"  Delta:     {'+' if delta >= 0 else ''}{delta:.1f}%")
else:
    print(f"\nNo optimized model found at {optimized_path}")
    print("Run optimize.py first: uv run python examples/OptimizedRAGPipeline/optimize.py")
