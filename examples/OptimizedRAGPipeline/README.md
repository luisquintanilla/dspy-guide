# OptimizedRAGPipeline

A complete, optimized RAG (Retrieval-Augmented Generation) system built with DSPy.

This capstone demonstrates the **full DSPy workflow** applied to the most common LLM use case: answering questions from a knowledge base.

## What you'll see

1. **`pipeline.py`** — A multi-module DSPy program: retrieve → rerank → answer
2. **`metrics.py`** — Quality metrics for RAG (answer correctness + groundedness)
3. **`optimize.py`** — Optimize the pipeline with BootstrapFewShot
4. **`evaluate.py`** — Evaluate before and after optimization
5. **`serve.py`** — Simple interactive loop to query the optimized pipeline

## Concepts used

- `dspy.Module` composition ([docs/06-custom-modules.md](../../docs/06-custom-modules.md))
- RAG retrieval pattern ([docs/07-retrieval-and-tools.md](../../docs/07-retrieval-and-tools.md))
- `dspy.Example` and datasets ([docs/08-data-and-examples.md](../../docs/08-data-and-examples.md))
- Metric functions ([docs/09-evaluation.md](../../docs/09-evaluation.md))
- `BootstrapFewShot` optimization ([docs/10-optimization.md](../../docs/10-optimization.md))
- Save/load ([docs/11-saving-loading.md](../../docs/11-saving-loading.md))

## How to run

```bash
# Step 1: Optimize the pipeline (creates optimized_rag.json)
export GITHUB_TOKEN="your-token-here"
uv run python examples/OptimizedRAGPipeline/optimize.py

# Step 2: Evaluate before vs. after
uv run python examples/OptimizedRAGPipeline/evaluate.py

# Step 3: Interactive query mode
uv run python examples/OptimizedRAGPipeline/serve.py
```
