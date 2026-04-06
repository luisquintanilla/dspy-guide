# Data and Examples

> **What you'll learn:** How to create `dspy.Example` objects, build datasets, and set up train/dev splits — the foundation for evaluation and optimization.

**Prerequisites:** [06-custom-modules.md](06-custom-modules.md)

---

## Why you need data

So far, every program in this guide has run on individual inputs — you type a question, the LM answers, and you eyeball whether it's good. That works for learning, but not for building reliable systems.

To **measure** and **improve** your programs, you need:

1. **Examples** — input/output pairs showing what "good" looks like
2. **A train set** — examples for the optimizer to learn from
3. **A dev set** — examples for measuring how well your program performs

This is the same concept as training and test sets in machine learning, but here you're optimizing **prompts**, not model weights.

---

## dspy.Example

A `dspy.Example` is a simple container for field name/value pairs:

```python
import dspy

example = dspy.Example(
    question="What is the capital of France?",
    answer="Paris"
)

print(example.question)  # "What is the capital of France?"
print(example.answer)    # "Paris"
```

It works like a dictionary with dot access:

```python
print(example["question"])         # Dict-style access works too
print(list(example.keys()))        # ["question", "answer"]

for key, value in example.items():
    print(f"{key}: {value}")
```

---

## Marking inputs with `.with_inputs()`

A critical concept: you must tell DSPy which fields are **inputs** (what the program receives) vs. **labels** (what the program should produce).

```python
example = dspy.Example(
    question="What is the capital of France?",   # ← input
    answer="Paris"                                # ← label (expected output)
).with_inputs("question")
```

After calling `.with_inputs()`, you can split the example:

```python
print(example.inputs())   # Example(question="What is the capital of France?")
print(example.labels())   # Example(answer="Paris")
```

**Why this matters:**
- During evaluation, DSPy calls `program(**example.inputs())` and compares the output to `example.labels()`.
- During optimization, the optimizer uses labels as supervision signal.
- If you forget `.with_inputs()`, evaluation and optimization will fail.

### Multiple inputs

```python
example = dspy.Example(
    context="France is a country in Europe. Its capital is Paris.",
    question="What is the capital of France?",
    answer="Paris"
).with_inputs("context", "question")

# Now:
# example.inputs()  → context + question
# example.labels()  → answer
```

---

## Building a dataset

A dataset is just a **list of Example objects**:

```python
trainset = [
    dspy.Example(question="What is 2+2?", answer="4").with_inputs("question"),
    dspy.Example(question="What is 3+3?", answer="6").with_inputs("question"),
    dspy.Example(question="Capital of France?", answer="Paris").with_inputs("question"),
    dspy.Example(question="Capital of Japan?", answer="Tokyo").with_inputs("question"),
]
```

**How many examples do you need?**

| Purpose | Typical size | Notes |
|---------|-------------|-------|
| **Training (for optimizer)** | 16–200 | More is better, but even 16 can work |
| **Dev (for evaluation)** | 50–500 | Enough to get a reliable score |
| **Test (final check)** | 100–1000 | Optional; used once at the end |

**Key insight:** DSPy optimizers are remarkably data-efficient. Unlike fine-tuning (which needs thousands of examples), DSPy's prompt optimizers often work well with just 16–50 training examples.

---

## Creating examples from existing data

### From a list of dictionaries

```python
raw_data = [
    {"question": "What is 2+2?", "answer": "4"},
    {"question": "What is 3+3?", "answer": "6"},
]

dataset = [
    dspy.Example(**row).with_inputs("question")
    for row in raw_data
]
```

### From a CSV file

```python
import csv

with open("data.csv") as f:
    reader = csv.DictReader(f)
    dataset = [
        dspy.Example(**row).with_inputs("question")
        for row in reader
    ]
```

### From a JSON file

```python
import json

with open("data.json") as f:
    raw_data = json.load(f)

dataset = [
    dspy.Example(**item).with_inputs("question")
    for item in raw_data
]
```

### Splitting into train/dev

```python
import random

random.seed(42)
random.shuffle(dataset)

split = int(0.8 * len(dataset))
trainset = dataset[:split]
devset = dataset[split:]

print(f"Train: {len(trainset)}, Dev: {len(devset)}")
```

---

## Inspecting examples

```python
example = dspy.Example(
    question="What is gravity?",
    answer="The force of attraction between masses"
).with_inputs("question")

# What fields does it have?
print(example.keys())     # ["question", "answer"]

# Get a plain dictionary
print(example.toDict())   # {"question": "...", "answer": "..."}

# Copy with modifications
modified = example.copy(answer="A fundamental force of nature")
print(modified.answer)    # "A fundamental force of nature"
print(example.answer)     # Original unchanged

# Remove a field
without_answer = example.without("answer")
print(list(without_answer.keys()))  # ["question"]
```

---

## Common mistakes

| Mistake | Fix |
|---------|-----|
| Forgetting `.with_inputs()` | Always call it — evaluation and optimization need it |
| Using the wrong field names | Field names must match your Signature's input/output names |
| Too few examples | Start with at least 16 for training, 50 for dev |
| Not shuffling before splitting | Always shuffle to avoid ordering bias |

---

## What's next

| Next step | Where |
|-----------|-------|
| Write metrics and evaluate programs | [09-evaluation.md](09-evaluation.md) |
| Try creating Example objects | [cookbook/example-objects.py](../cookbook/example-objects.py) |
