# Evaluation

> **What you'll learn:** How to write metric functions and use `dspy.Evaluate` to measure your program's quality — the prerequisite for optimization.

**Prerequisites:** [08-data-and-examples.md](08-data-and-examples.md)

---

## Why evaluate?

You've built a DSPy program. It works on a few test inputs. But is it **good**?

Without evaluation, you're stuck in "eyeball mode" — running examples one at a time and guessing whether the output is acceptable. This doesn't scale, and it doesn't tell you whether changes made things better or worse.

**Evaluation gives you a number.** A score that says "this program gets 73% of answers right." Now you can:

- Compare two program versions objectively
- Decide whether to ship an update
- **Feed the score to an optimizer** (next doc) to improve automatically

---

## Metric functions

A metric is a Python function with this signature:

```python
def my_metric(example, prediction, trace=None):
    """
    Args:
        example:    The gold Example (inputs + expected labels)
        prediction: The Prediction returned by your program
        trace:      Execution trace (rarely used; accept for compatibility)

    Returns:
        bool:  True/False (converted to 1.0/0.0)
        float: A score, typically between 0.0 and 1.0
    """
    ...
```

### Exact match

The simplest metric — does the prediction match the expected answer?

```python
def exact_match(example, prediction, trace=None):
    return prediction.answer.strip().lower() == example.answer.strip().lower()
```

### Substring containment

More lenient — does the prediction contain the expected answer somewhere?

```python
def answer_contained(example, prediction, trace=None):
    return example.answer.lower() in prediction.answer.lower()
```

### Numeric score

Return a float for partial credit:

```python
def keyword_coverage(example, prediction, trace=None):
    """Score by what fraction of expected keywords appear in the answer."""
    expected_words = set(example.answer.lower().split())
    predicted_words = set(prediction.answer.lower().split())
    if not expected_words:
        return 0.0
    overlap = expected_words & predicted_words
    return len(overlap) / len(expected_words)
```

### Multi-condition metrics

Combine multiple checks:

```python
def quality_metric(example, prediction, trace=None):
    """Check correctness AND conciseness."""
    is_correct = example.answer.lower() in prediction.answer.lower()
    is_concise = len(prediction.answer.split()) < 50
    return is_correct and is_concise
```

### LM-as-judge

Use a language model to judge quality — useful when human judgment is hard to express as code:

```python
import dspy

class JudgeAnswer(dspy.Signature):
    """Judge whether the predicted answer is semantically correct
    given the expected answer. Allow for paraphrasing."""

    expected_answer: str = dspy.InputField()
    predicted_answer: str = dspy.InputField()
    is_correct: bool = dspy.OutputField()

judge = dspy.Predict(JudgeAnswer)

def lm_judge_metric(example, prediction, trace=None):
    result = judge(
        expected_answer=example.answer,
        predicted_answer=prediction.answer,
    )
    return result.is_correct
```

**Trade-offs:**

| Metric type | Pros | Cons |
|-------------|------|------|
| Exact match | Fast, deterministic | Brittle (misses paraphrases) |
| Substring | More flexible | Can match false positives |
| Keyword overlap | Partial credit | Ignores word order and meaning |
| LM-as-judge | Understands semantics | Slow, costs API calls, non-deterministic |

---

## Running evaluation with dspy.Evaluate

```python
import dspy

# 1. Create your devset
devset = [
    dspy.Example(question="Capital of France?", answer="Paris").with_inputs("question"),
    dspy.Example(question="Capital of Japan?", answer="Tokyo").with_inputs("question"),
    dspy.Example(question="Capital of Germany?", answer="Berlin").with_inputs("question"),
    # ... more examples
]

# 2. Define your metric
def exact_match(example, prediction, trace=None):
    return prediction.answer.strip().lower() == example.answer.strip().lower()

# 3. Create the evaluator
evaluator = dspy.Evaluate(
    devset=devset,
    metric=exact_match,
    num_threads=4,
    display_progress=True,
    display_table=True,    # Show results as a table
)

# 4. Evaluate your program
program = dspy.Predict("question -> answer")
result = evaluator(program)
```

### What you get back

```python
# Overall score (percentage)
print(f"Score: {result.score}%")     # e.g., "Score: 66.67%"

# Per-example details
for example, prediction, score in result.results:
    status = "✓" if score else "✗"
    print(f"  {status} Q: {example.question} → {prediction.answer} (expected: {example.answer})")
```

### Evaluate parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `devset` | *required* | List of `dspy.Example` with `.with_inputs()` |
| `metric` | *required* | Metric function |
| `num_threads` | auto | Parallel evaluation threads |
| `display_progress` | `False` | Show progress bar |
| `display_table` | `False` | Show results table (`True`, `False`, or max rows as int) |
| `max_errors` | `None` | Max errors before stopping |
| `failure_score` | `0.0` | Score for examples that raise exceptions |

---

## A complete evaluation workflow

```python
import os
import dspy

# Configure
lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)

# Build dataset
devset = [
    dspy.Example(question="What is photosynthesis?",
                 answer="The process by which plants convert sunlight into energy"
                 ).with_inputs("question"),
    dspy.Example(question="What is gravity?",
                 answer="The force of attraction between masses"
                 ).with_inputs("question"),
    # ... more examples
]

# Define metric
def answer_quality(example, prediction, trace=None):
    """Check if key concepts from the expected answer appear in the prediction."""
    key_words = set(example.answer.lower().split())
    pred_words = set(prediction.answer.lower().split())
    overlap = len(key_words & pred_words) / len(key_words)
    return overlap >= 0.5  # At least 50% keyword overlap

# Build program
program = dspy.ChainOfThought("question -> answer")

# Evaluate
evaluator = dspy.Evaluate(devset=devset, metric=answer_quality, display_progress=True)
result = evaluator(program)
print(f"\nOverall score: {result.score}%")
```

---

## Common mistakes

| Mistake | Fix |
|---------|-----|
| Metric doesn't accept `trace` parameter | Always add `trace=None` as third parameter |
| Accessing wrong field names in metric | Check your Signature — field names must match |
| Forgetting `.with_inputs()` on examples | Evaluation calls `program(**example.inputs())` — needs it |
| Using the same data for training and evaluation | Always use separate train/dev splits |

---

## What's next

| Next step | Where |
|-----------|-------|
| **Optimize your program automatically** | [10-optimization.md](10-optimization.md) |
| Try writing metrics | [cookbook/write-metric.py](../cookbook/write-metric.py) |
| Run an evaluation | [cookbook/evaluate-program.py](../cookbook/evaluate-program.py) |
