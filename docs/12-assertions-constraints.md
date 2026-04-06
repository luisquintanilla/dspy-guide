# Output Validation and Refinement

> **What you'll learn:** How to validate and improve LM outputs using `dspy.Refine` and `dspy.BestOfN` — ensuring your programs produce quality results.

**Prerequisites:** [10-optimization.md](10-optimization.md)

---

## Why validate outputs?

Even optimized programs sometimes produce bad outputs — wrong format, missing information, factual errors. You need a way to catch these and either retry or improve them.

DSPy provides two built-in strategies for output validation:

| Strategy | How it works | Best for |
|----------|-------------|----------|
| **`dspy.BestOfN`** | Generate N candidates, pick the best one | When quality varies and you want the best attempt |
| **`dspy.Refine`** | Generate, evaluate, get feedback, retry with hints | When you want iterative improvement with feedback |

---

## BestOfN — pick the best from multiple attempts

`dspy.BestOfN` runs your module multiple times (with temperature to get variation) and returns the output with the highest reward score.

```python
import os
import dspy

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)

# Your base module
summarizer = dspy.Predict("text -> summary")

# Reward function: score each output
def summary_quality(kwargs, prediction):
    """Score summaries: prefer concise but informative ones."""
    summary = prediction.summary
    word_count = len(summary.split())
    # Prefer summaries between 10-30 words
    if 10 <= word_count <= 30:
        return 1.0
    elif word_count < 10:
        return 0.3  # Too short
    else:
        return 0.5  # Too long

# Wrap with BestOfN
best_summarizer = dspy.BestOfN(
    module=summarizer,
    N=3,                       # Generate 3 candidates
    reward_fn=summary_quality, # Score each one
    threshold=0.9,             # Stop early if score >= 0.9
)

result = best_summarizer(text="The James Webb Space Telescope has captured "
                              "unprecedented images of distant galaxies, "
                              "revealing details about early universe formation.")
print(f"Best summary: {result.summary}")
```

### How BestOfN works

1. Run the module N times with `temperature=1.0` (varied outputs)
2. Score each output with `reward_fn(kwargs, prediction)`
3. If any score meets `threshold`, stop early
4. Return the highest-scoring prediction

### Key parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `module` | `dspy.Module` | The module to run multiple times |
| `N` | `int` | Number of candidates to generate |
| `reward_fn` | `Callable` | `(kwargs, prediction) -> float` — scores each output |
| `threshold` | `float` | Stop early if any candidate reaches this score |

---

## Refine — iterative improvement with feedback

`dspy.Refine` goes further: when an output doesn't meet the threshold, it asks an LM to generate feedback, then retries with that feedback as a hint.

```python
# Your base module
qa = dspy.ChainOfThought("question -> answer")

# Reward function
def answer_quality(kwargs, prediction):
    answer = prediction.answer
    # Check for substance
    if len(answer.split()) < 5:
        return 0.2   # Too terse
    if "I don't know" in answer:
        return 0.1   # Gave up
    return 1.0        # Acceptable

# Wrap with Refine
refined_qa = dspy.Refine(
    module=qa,
    N=3,                      # Max attempts
    reward_fn=answer_quality,
    threshold=0.8,            # Stop when quality is good enough
)

result = refined_qa(question="Explain how neural networks learn through backpropagation.")
print(result.answer)
```

### How Refine works

1. Run the module on the input
2. Score the output with `reward_fn`
3. If score < threshold:
   - Ask an LM to analyze what went wrong and suggest improvements
   - Retry with the feedback injected as a hint
4. Repeat up to N times
5. Return the best-scoring output

### Refine vs BestOfN

| Feature | BestOfN | Refine |
|---------|---------|--------|
| **Strategy** | Independent attempts | Iterative improvement |
| **Feedback** | None — just retry | LM-generated feedback between attempts |
| **Cost** | N × (1 LM call) | N × (1 LM call + 1 feedback call) |
| **Best when** | Quality varies randomly | Output can be improved with hints |

---

## Validation patterns in forward()

You can also add validation directly in your module's `forward()` method using plain Python:

```python
class ValidatedClassifier(dspy.Module):
    def __init__(self):
        super().__init__()
        self.classify = dspy.Predict(
            "text -> category: Literal['tech', 'sports', 'politics', 'other']"
        )

    def forward(self, text, max_retries=3):
        valid_categories = {"tech", "sports", "politics", "other"}

        for attempt in range(max_retries):
            result = self.classify(text=text)
            if result.category in valid_categories:
                return result

        # Fallback after all retries
        return dspy.Prediction(category="other")
```

This is simpler than `BestOfN`/`Refine` and works well for straightforward format validation.

---

## When to use what

| Scenario | Approach |
|----------|----------|
| Output must be one of N valid values | Plain validation in `forward()` |
| Quality varies, want the best of several tries | `dspy.BestOfN` |
| Output can be iteratively improved with feedback | `dspy.Refine` |
| Hard format constraint (JSON, specific fields) | Typed outputs + plain validation |

---

## Common mistakes

| Mistake | Fix |
|---------|-----|
| Setting N too high | Start with 3–5; diminishing returns after that |
| Reward function always returns 1.0 | Make the function discriminating — return different scores |
| Using Refine when BestOfN suffices | Refine costs more (extra LM call per retry); use BestOfN first |
| Forgetting that each attempt costs API calls | N=5 means 5× the cost of a single call |

---

## What's next

| Next step | Where |
|-----------|-------|
| Advanced patterns (caching, streaming, history) | [13-advanced-patterns.md](13-advanced-patterns.md) |
| See validation in action | [cookbook/output-validation.py](../cookbook/output-validation.py) |
