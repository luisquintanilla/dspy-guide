# Optimization

> **What you'll learn:** How DSPy optimizers automatically improve your program's prompts — the "aha moment" that makes DSPy fundamentally different from manual prompting.

**Prerequisites:** [08-data-and-examples.md](08-data-and-examples.md), [09-evaluation.md](09-evaluation.md)

---

## The big idea

Up to this point, you've been writing DSPy programs that work — Signatures, Modules, Predictors, even multi-step pipelines. But the prompts DSPy generates are generic. They haven't been tuned for your specific task.

**What if DSPy could automatically find better prompts for you?**

That's exactly what optimizers do:

```
Your program + training data + metric → Optimized program (better prompts, automatically)
```

This is DSPy's biggest differentiator. Instead of manually tweaking prompts through trial and error, you define **what** success looks like (the metric), provide **examples** of good inputs/outputs (the training data), and let DSPy figure out **how** to prompt the LM effectively.

---

## What optimization actually does

When you "optimize" (or "compile") a DSPy program, the optimizer:

1. **Discovers** all the `Predict` modules in your program (via `named_predictors()`)
2. **Runs** your program on training examples using a teacher model
3. **Captures** execution traces from successful runs (where the metric passes)
4. **Extracts** input/output pairs from those traces as few-shot demonstrations
5. **Injects** these demonstrations into your program's predictors

The result: each predictor now has carefully chosen few-shot examples in its prompt, teaching the LM by showing it exactly what good behavior looks like for your task.

```
Before optimization:
┌─────────────────────────────┐
│ Instructions: "Given the    │
│ question, produce an answer" │
│                             │
│ Question: {input}           │
│ Answer:                     │
└─────────────────────────────┘

After optimization:
┌─────────────────────────────┐
│ Instructions: "Given the    │
│ question, produce an answer" │
│                             │
│ --- Example 1 ---           │
│ Question: "What is 2+2?"    │
│ Answer: "4"                 │
│                             │
│ --- Example 2 ---           │
│ Question: "Capital of UK?"  │
│ Answer: "London"            │
│                             │
│ Question: {input}           │
│ Answer:                     │
└─────────────────────────────┘
```

---

## BootstrapFewShot — your first optimizer

`BootstrapFewShot` is the simplest optimizer. It generates few-shot demonstrations by running your program on training data and keeping the traces where the metric succeeds.

```python
import os
import dspy

# Configure
lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)

# 1. Define your program
program = dspy.ChainOfThought("question -> answer")

# 2. Create training data
trainset = [
    dspy.Example(question="What is 15% of 200?", answer="30").with_inputs("question"),
    dspy.Example(question="What is 2^8?", answer="256").with_inputs("question"),
    dspy.Example(question="If x + 5 = 12, what is x?", answer="7").with_inputs("question"),
    # ... more examples (16+ recommended)
]

# 3. Define your metric
def exact_match(example, prediction, trace=None):
    return prediction.answer.strip() == example.answer.strip()

# 4. Optimize!
from dspy.teleprompt import BootstrapFewShot

optimizer = BootstrapFewShot(
    metric=exact_match,
    max_bootstrapped_demos=4,   # Max auto-generated demos per predictor
    max_labeled_demos=4,        # Max labeled demos from trainset per predictor
    max_rounds=1,               # Number of bootstrap attempts per example
)

optimized_program = optimizer.compile(
    student=program,
    trainset=trainset,
)
```

### What just happened?

1. The optimizer ran `program` on each training example.
2. For examples where `exact_match` returned `True`, it captured the full execution trace.
3. It extracted input/output pairs from successful traces as "bootstrapped demos."
4. It injected these demos (plus some labeled examples from `trainset`) into the program's predictors.

Now `optimized_program` contains few-shot examples that teach the LM how to answer correctly.

### Key parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `metric` | `None` | Function to judge quality: `(example, prediction, trace) -> bool or float` |
| `max_bootstrapped_demos` | `4` | Max auto-generated demos per predictor |
| `max_labeled_demos` | `16` | Max labeled demos from trainset |
| `max_rounds` | `1` | Bootstrap attempts per training example |
| `metric_threshold` | `None` | For numeric metrics: accept if score ≥ threshold |

---

## BootstrapFewShotWithRandomSearch

`BootstrapFewShotWithRandomSearch` extends `BootstrapFewShot` by trying multiple random configurations and picking the best one:

```python
from dspy.teleprompt import BootstrapFewShotWithRandomSearch

optimizer = BootstrapFewShotWithRandomSearch(
    metric=exact_match,
    max_bootstrapped_demos=4,
    max_labeled_demos=4,
    num_candidate_programs=8,  # Try 8 different demo configurations
)

optimized = optimizer.compile(
    student=program,
    trainset=trainset,
)
```

**What it tries:**
1. Zero-shot (no demos)
2. Labeled demos only (from trainset)
3. Standard BootstrapFewShot
4. Random permutations of demos (seeds 0+)

It evaluates each candidate and returns the best one. This is more thorough than plain `BootstrapFewShot` but takes longer.

**When to use it:** When you have time to explore and want the best demo configuration automatically.

---

## MIPROv2 — instruction optimization

`MIPROv2` is the most powerful optimizer. It optimizes not just the few-shot examples, but also the **instructions** (the text that tells the LM what to do):

```python
from dspy.teleprompt import MIPROv2

optimizer = MIPROv2(
    metric=exact_match,
    auto="light",     # "light", "medium", or "heavy"
)

optimized = optimizer.compile(
    student=program,
    trainset=trainset,
)
```

### How it differs from BootstrapFewShot

| Feature | BootstrapFewShot | MIPROv2 |
|---------|------------------|---------|
| **Few-shot demos** | ✅ Generates and selects | ✅ Generates and selects |
| **Instruction optimization** | ❌ Uses your original instructions | ✅ Generates and tests better instructions |
| **Search strategy** | Single pass | Iterative trials with scoring |
| **Speed** | Fast (minutes) | Slower (more LM calls) |
| **Best for** | Quick experiments, prototyping | Production-grade optimization |

### Auto-tuning modes

| Mode | Behavior | Use when... |
|------|----------|-------------|
| `"light"` | Fewer candidates, fewer trials | Quick iteration, small budgets |
| `"medium"` | Balanced exploration | Most production use cases |
| `"heavy"` | Many candidates, thorough search | Maximum quality, cost doesn't matter |

---

## Comparing before and after

Always evaluate before AND after optimization so you can see the improvement:

```python
# Set up evaluator
evaluator = dspy.Evaluate(
    devset=devset,
    metric=exact_match,
    display_progress=True,
)

# Evaluate baseline
baseline_score = evaluator(program)
print(f"Before optimization: {baseline_score.score}%")

# Optimize
optimized = optimizer.compile(student=program, trainset=trainset)

# Evaluate optimized
optimized_score = evaluator(optimized)
print(f"After optimization:  {optimized_score.score}%")
```

---

## Saving and loading optimized programs

After optimization, **save your program** so you don't have to re-optimize:

```python
# Save the optimized state (demos + signatures)
optimized.save("optimized_program.json")

# Later, load it back
loaded = dspy.ChainOfThought("question -> answer")
loaded.load("optimized_program.json")

# Use the loaded program — it has the optimized demos
result = loaded(question="What is 3^4?")
```

**What gets saved:** The few-shot demos, signature definitions, and LM configuration for each predictor. Not the training data or metric — just the optimized state.

For custom modules:

```python
# Save
optimized_pipeline.save("my_pipeline.json")

# Load into a fresh instance of the SAME class
fresh = MyPipeline()
fresh.load("my_pipeline.json")
```

---

## The compile mental model

Think of `optimizer.compile()` like a compiler in traditional programming:

| Programming | DSPy |
|-------------|------|
| Source code | Your Module (Signatures + forward logic) |
| Test suite | Training data + metric |
| Compiler | Optimizer (BootstrapFewShot, MIPROv2, etc.) |
| Compiled binary | Optimized program (with tuned prompts) |

Just as a compiler transforms your code into efficient machine code, a DSPy optimizer transforms your program into effective prompts. You write the **logic**, the optimizer finds the **prompts**.

---

## Which optimizer should I use?

| Situation | Optimizer | Why |
|-----------|-----------|-----|
| First experiment, quick feedback | `BootstrapFewShot` | Fast, simple, good baseline |
| Want to explore demo configurations | `BootstrapFewShotWithRandomSearch` | Automatically finds best demo mix |
| Production quality, instruction tuning | `MIPROv2(auto="light")` | Optimizes instructions AND demos |
| Maximum quality, cost not an issue | `MIPROv2(auto="heavy")` | Most thorough search |

**Start simple:** Use `BootstrapFewShot` first. If you need better results, graduate to `MIPROv2`.

---

## Common mistakes

| Mistake | Fix |
|---------|-----|
| Optimizing without a metric | You MUST define a metric — the optimizer needs a signal |
| Too few training examples | Use at least 16; more is better |
| Using the same data for training and evaluation | Always use separate train/dev sets |
| Expecting optimization to fix a bad program | Optimization improves prompts, not logic — fix your Module first |
| Not saving after optimization | Always save — optimization costs API calls, don't redo it |

---

## What's next

| Next step | Where |
|-----------|-------|
| Save and load programs | [11-saving-loading.md](11-saving-loading.md) |
| Add output constraints | [12-assertions-constraints.md](12-assertions-constraints.md) |
| See optimization end-to-end | [examples/06-optimized-classifier.py](../examples/06-optimized-classifier.py) |
| Try BootstrapFewShot | [cookbook/optimize-bootstrap-fewshot.py](../cookbook/optimize-bootstrap-fewshot.py) |
| Try MIPROv2 | [cookbook/optimize-mipro.py](../cookbook/optimize-mipro.py) |
