"""
TweetGenerator — evaluate.py

Evaluate tweet quality before and after optimization.

Usage:
    export GITHUB_TOKEN="your-token-here"
    uv run python examples/TweetGenerator/evaluate.py
"""

import os
import sys

import dspy

sys.path.insert(0, os.path.dirname(__file__))
from generator import TweetGenerator
from metrics import combined_quality, has_hashtags, length_ok, not_too_short, topic_relevant

# --- Configure ---
lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)

# --- Dev set (different topics than training!) ---
devset = [
    dspy.Example(topic="TypeScript vs JavaScript", tone="informative"),
    dspy.Example(topic="space exploration milestones", tone="excited"),
    dspy.Example(topic="data privacy regulations", tone="thoughtful"),
    dspy.Example(topic="debugging strategies", tone="humorous"),
    dspy.Example(topic="renewable energy innovation", tone="excited"),
    dspy.Example(topic="importance of testing", tone="informative"),
    dspy.Example(topic="AI in education", tone="thoughtful"),
    dspy.Example(topic="microservices vs monoliths", tone="informative"),
]
devset = [ex.with_inputs("topic", "tone") for ex in devset]


def evaluate_pipeline(name, generator):
    """Run evaluation and show detailed results."""
    print(f"\n{'=' * 60}")
    print(f"Evaluating: {name}")
    print(f"{'=' * 60}")

    evaluator = dspy.Evaluate(
        devset=devset,
        metric=combined_quality,
        num_threads=1,
        display_progress=True,
    )
    result = evaluator(generator)

    # Show individual results
    for example, prediction, score in result.results:
        status = "✓" if score else "✗"
        tweet_preview = prediction.tweet[:60] + "..." if len(prediction.tweet) > 60 else prediction.tweet
        checks = {
            "len": length_ok(example, prediction),
            "tags": has_hashtags(example, prediction),
            "topic": topic_relevant(example, prediction),
            "min": not_too_short(example, prediction),
        }
        failed = [k for k, v in checks.items() if not v]
        fail_str = f" (failed: {', '.join(failed)})" if failed else ""
        print(f"  {status} [{example.tone:11s}] {tweet_preview}{fail_str}")

    print(f"\nScore: {result.score}%")
    return result.score


# --- Baseline ---
baseline_score = evaluate_pipeline("BASELINE", TweetGenerator())

# --- Optimized (if available) ---
optimized_path = os.path.join(os.path.dirname(__file__), "optimized_generator.json")
if os.path.exists(optimized_path):
    optimized = TweetGenerator()
    optimized.load(optimized_path)
    optimized_score = evaluate_pipeline("OPTIMIZED", optimized)

    print(f"\n{'=' * 60}")
    print(f"COMPARISON")
    print(f"{'=' * 60}")
    print(f"  Baseline:  {baseline_score}%")
    print(f"  Optimized: {optimized_score}%")
    delta = optimized_score - baseline_score
    print(f"  Delta:     {'+' if delta >= 0 else ''}{delta:.1f}%")
else:
    print(f"\nNo optimized model found. Run optimize.py first.")
