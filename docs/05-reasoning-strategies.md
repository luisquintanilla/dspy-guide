# Reasoning Strategies

> **What you'll learn:** How `dspy.ChainOfThought` and `dspy.ProgramOfThought` make the LM reason step-by-step before producing an answer — and when to use each.

**Prerequisites:** [03-predict-module.md](03-predict-module.md)

---

## Why reasoning matters

`dspy.Predict` asks the LM to produce an answer directly. This works for simple tasks, but for anything requiring logic, math, or multi-step thinking, a direct answer is often wrong.

```python
import dspy

# Direct prediction — often gets complex questions wrong
direct = dspy.Predict("question -> answer")
result = direct(question="If a train travels 120 km in 2 hours, and then 90 km in 1.5 hours, "
                         "what is its average speed for the entire trip?")
print(result.answer)  # Might be wrong — the LM didn't "think" about it
```

The solution: **make the LM think step-by-step before answering.**

---

## ChainOfThought

`dspy.ChainOfThought` works exactly like `Predict`, but it automatically adds a `reasoning` field that the LM fills in *before* producing the final output.

```python
import dspy

# Chain-of-thought: the LM reasons before answering
cot = dspy.ChainOfThought("question -> answer")
result = cot(question="If a train travels 120 km in 2 hours, and then 90 km in 1.5 hours, "
                       "what is its average speed for the entire trip?")

print(f"Reasoning: {result.reasoning}")
print(f"Answer: {result.answer}")
```

**Output:**
```
Reasoning: Total distance = 120 + 90 = 210 km. Total time = 2 + 1.5 = 3.5 hours.
           Average speed = 210 / 3.5 = 60 km/h.
Answer: 60 km/h
```

### How it works

`ChainOfThought` doesn't change your signature. It *extends* it by adding a hidden `reasoning` field before your outputs. The LM fills in the reasoning first, which improves the quality of the final answer.

```
Your signature:        question -> answer
What ChainOfThought
actually sends:        question -> reasoning, answer
```

You can access `result.reasoning` to see the LM's thought process, or ignore it and just use `result.answer`.

### When to use ChainOfThought

| Task | Predict | ChainOfThought |
|------|---------|----------------|
| Simple factual lookup | ✅ | Overkill |
| Math / logic problems | Often wrong | ✅ |
| Multi-step reasoning | Often wrong | ✅ |
| Classification with nuance | May work | ✅ Better |
| Simple extraction | ✅ | Unnecessary |

**Rule of thumb:** If a human would need to think for more than a second, use `ChainOfThought`.

---

## ChainOfThought with typed outputs

ChainOfThought works with all the typed outputs from [04-typed-outputs.md](04-typed-outputs.md):

```python
from typing import Literal
import dspy

classify = dspy.ChainOfThought("review -> sentiment: Literal['positive', 'negative', 'mixed']")
result = classify(review="The food was incredible but the service was painfully slow.")

print(f"Reasoning: {result.reasoning}")
print(f"Sentiment: {result.sentiment}")
# Reasoning: The review praises the food quality but criticizes the service speed...
# Sentiment: mixed
```

---

## ChainOfThought with class-based signatures

```python
import dspy


class SolveMath(dspy.Signature):
    """Solve the math problem step by step."""

    problem: str = dspy.InputField()
    answer: float = dspy.OutputField(desc="The numeric answer")


solver = dspy.ChainOfThought(SolveMath)
result = solver(problem="A store offers a 20% discount on a $150 item. "
                        "If tax is 8%, what is the final price?")

print(f"Reasoning: {result.reasoning}")
print(f"Answer: ${result.answer}")
```

---

## ProgramOfThought

`dspy.ProgramOfThought` takes a different approach: instead of reasoning in natural language, it asks the LM to **write and execute code** to solve the problem.

> **Requirement:** ProgramOfThought requires [Deno](https://deno.land) to be installed for code execution. Install with `winget install DenoLand.Deno` (Windows) or `curl -fsSL https://deno.land/install.sh | sh` (macOS/Linux).

```python
import dspy

pot = dspy.ProgramOfThought("question -> answer: float")
result = pot(question="What is the sum of the first 100 prime numbers?")

print(f"Answer: {result.answer}")
```

### When to use ProgramOfThought

| Scenario | ChainOfThought | ProgramOfThought |
|----------|----------------|------------------|
| Word problems | ✅ | ✅ |
| Precise arithmetic | Can make errors | ✅ More reliable |
| Complex calculations | May struggle | ✅ |
| Qualitative reasoning | ✅ | ❌ |
| Data manipulation | ❌ | ✅ |

**Rule of thumb:** If the task involves precise calculations that code can handle, consider `ProgramOfThought`. For qualitative reasoning, stick with `ChainOfThought`.

---

## Comparing strategies side by side

```python
import dspy

question = "Two dice are tossed. What is the probability that the sum equals 7?"

# Strategy 1: Direct (often wrong for probability)
direct = dspy.Predict("question -> answer: float")

# Strategy 2: Chain of thought (reasons step by step)
cot = dspy.ChainOfThought("question -> answer: float")

# Strategy 3: Program of thought (writes code to calculate)
pot = dspy.ProgramOfThought("question -> answer: float")

print("Direct:  ", direct(question=question).answer)
print("CoT:     ", cot(question=question).answer)
print("PoT:     ", pot(question=question).answer)
# Correct answer: 0.1667 (6 favorable outcomes out of 36)
```

---

## Reasoning modules are still modules

An important insight: `ChainOfThought` and `ProgramOfThought` are just modules. They have the same interface as `Predict`:

- Same signature syntax
- Same keyword arguments for calling
- Same `Prediction` return type
- Same composability with other modules

This means you can **swap strategies** without changing any other code:

```python
# Start simple
module = dspy.Predict("question -> answer")

# Need better results? Just change this one line:
module = dspy.ChainOfThought("question -> answer")

# Everything else stays the same
result = module(question="...")
print(result.answer)
```

---

## What's next

| Next step | Where |
|-----------|-------|
| Build custom multi-step modules | [06-custom-modules.md](06-custom-modules.md) |
| Add retrieval (RAG) and tools | [07-retrieval-and-tools.md](07-retrieval-and-tools.md) |
| Try ChainOfThought | [cookbook/chain-of-thought.py](../cookbook/chain-of-thought.py) |
