# TweetGenerator

A content generation system with quality constraints, built with DSPy.

This capstone demonstrates using DSPy for **creative generation** with **measurable quality** — generating tweets that are on-topic, properly formatted, and engaging.

## What you'll see

1. **`generator.py`** — A DSPy module that generates tweets with topic awareness and hashtags
2. **`metrics.py`** — Quality metrics: length constraints, hashtag presence, relevance
3. **`optimize.py`** — Optimize the generator with BootstrapFewShot
4. **`evaluate.py`** — Evaluate quality before and after optimization

## Concepts used

- Class-based signatures with typed fields ([docs/02-signatures.md](../../docs/02-signatures.md))
- `dspy.Module` composition ([docs/06-custom-modules.md](../../docs/06-custom-modules.md))
- Metric functions ([docs/09-evaluation.md](../../docs/09-evaluation.md))
- `BootstrapFewShot` optimization ([docs/10-optimization.md](../../docs/10-optimization.md))
- Output validation patterns ([docs/12-assertions-constraints.md](../../docs/12-assertions-constraints.md))

## How to run

```bash
# Step 1: Optimize the generator
export GITHUB_TOKEN="your-token-here"
uv run python examples/TweetGenerator/optimize.py

# Step 2: Evaluate quality
uv run python examples/TweetGenerator/evaluate.py
```
