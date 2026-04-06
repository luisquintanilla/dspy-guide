# Saving and Loading

> **What you'll learn:** How to save optimized programs to disk and load them later — so you optimize once and deploy forever.

**Prerequisites:** [10-optimization.md](10-optimization.md)

---

## Why save?

Optimization costs API calls and time. Once you've found good prompts, you don't want to re-optimize every time you restart your script. Saving captures the optimized state so you can:

- **Deploy** an optimized program to production
- **Share** optimized prompts with teammates
- **Version** your prompts alongside your code (check them into git)
- **Compare** different optimization runs

---

## Save and load state

The most common pattern: save the optimized **state** (demos, signatures) to a JSON file.

```python
import dspy

# After optimization...
optimized_program.save("my_program.json")

# Later, create a fresh instance and load the state
fresh = MyProgram()
fresh.load("my_program.json")

# Use it — it has the optimized demos and signatures
result = fresh(question="What is DSPy?")
```

### What gets saved

| Saved | Not saved |
|-------|-----------|
| Few-shot demos (per predictor) | Training data |
| Signature definitions | Metric function |
| LM configuration (model name) | API keys (by default) |

The saved file is a JSON object mapping each predictor's name to its state:

```json
{
  "predictor_name": {
    "demos": [
      {"question": "What is 2+2?", "answer": "4"},
      {"question": "Capital of France?", "answer": "Paris"}
    ],
    "signature": "question -> answer",
    "lm": {"model": "openai/gpt-4o-mini"}
  }
}
```

---

## Save and load for custom modules

For custom `dspy.Module` subclasses, the pattern is the same — but you must create a fresh instance of the **same class** before loading:

```python
class MyRAGPipeline(dspy.Module):
    def __init__(self):
        super().__init__()
        self.retrieve_query = dspy.Predict("question -> search_query")
        self.answer = dspy.ChainOfThought("context, question -> answer")

    def forward(self, question):
        query = self.retrieve_query(question=question).search_query
        context = self.retrieve(query)
        return self.answer(context=context, question=question)

    def retrieve(self, query):
        return "..."  # your retrieval logic

# Save after optimization
optimized_pipeline.save("rag_pipeline.json")

# Load into a fresh instance of the SAME class
fresh_pipeline = MyRAGPipeline()
fresh_pipeline.load("rag_pipeline.json")
```

**Important:** The class definition must match. If you change `__init__` (add/remove predictors), the saved state won't load correctly.

---

## Saving the full program (with code)

For maximum portability, you can save the entire program — architecture and state — using `save_program=True`:

```python
# Save everything (architecture + state)
optimized.save("my_program_dir", save_program=True)

# Load without needing the original class definition
loaded = dspy.load("my_program_dir")
result = loaded(question="What is gravity?")
```

This uses `cloudpickle` under the hood, so it captures the full Python object. Use this when you want to share a program without requiring the recipient to have the class code.

**Trade-offs:**

| Approach | Pros | Cons |
|----------|------|------|
| `.save("file.json")` | Portable, human-readable, version-controllable | Requires matching class definition |
| `.save("dir", save_program=True)` | Self-contained, no class code needed | Not human-readable, pickle security risks |

---

## Version control your prompts

Since `.save()` produces a JSON file, you can commit it alongside your code:

```
my_project/
├── pipeline.py           ← Your Module class
├── optimized_state.json  ← Optimized demos and signatures
├── optimize.py           ← Script that produces optimized_state.json
└── serve.py              ← Loads optimized_state.json and serves
```

This gives you prompt versioning — you can diff changes, roll back, and track which optimization produced which results.

---

## Common mistakes

| Mistake | Fix |
|---------|-----|
| Loading into a different class than was saved | Use the same Module subclass |
| Forgetting to save after optimization | Always save — optimization is expensive |
| Saving API keys accidentally | Keys are excluded by default; don't use `allow_unsafe_lm_state=True` |
| Changing `__init__` after saving | Re-optimize if you modify the module structure |

---

## What's next

| Next step | Where |
|-----------|-------|
| Add output constraints | [12-assertions-constraints.md](12-assertions-constraints.md) |
| Advanced patterns | [13-advanced-patterns.md](13-advanced-patterns.md) |
| Try saving/loading | [cookbook/save-load-program.py](../cookbook/save-load-program.py) |
