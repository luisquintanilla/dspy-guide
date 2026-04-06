# Advanced Patterns

> **What you'll learn:** Caching, streaming, inspecting LM history, and best practices for production DSPy programs.

**Prerequisites:** [10-optimization.md](10-optimization.md)

---

## Caching

DSPy automatically caches LM calls to avoid redundant API requests. This speeds up development and saves money.

### How it works

DSPy uses a two-level cache:

1. **Memory cache** — In-process LRU cache (fast, lost on restart)
2. **Disk cache** — Persistent file cache in `~/.dspy_cache/` (survives restarts)

Both are **enabled by default**. When you call an LM with the same inputs, DSPy returns the cached response instantly.

### Controlling caching

```python
import os
import dspy

# Disable cache for a specific LM
lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"],
              cache=False)  # No caching for this LM

# Or configure cache globally
from dspy.clients import configure_cache

configure_cache(
    enable_disk_cache=True,
    enable_memory_cache=True,
    disk_cache_dir="~/.dspy_cache",     # Default location
    disk_size_limit_bytes=30e9,         # 30 GB limit
    memory_max_entries=1_000_000,       # Max in-memory entries
)
```

### Clearing the cache

```python
# Reset in-memory cache
dspy.cache.reset_memory_cache()
```

Or delete the disk cache directory:

```bash
rm -rf ~/.dspy_cache
```

### When caching matters

| Scenario | Caching helps? |
|----------|---------------|
| Development/debugging (same inputs repeatedly) | ✅ Saves API calls |
| Optimization (many runs on training data) | ✅ Dramatically faster |
| Production (unique inputs each time) | ⚠️ Less impactful |
| Benchmarking (need fresh responses) | ❌ Disable it |

---

## Inspecting LM history

DSPy records every LM call. This is invaluable for debugging — you can see exactly what prompt was sent and what the LM returned.

### Quick inspection

```python
import dspy

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)

# Run something
qa = dspy.Predict("question -> answer")
result = qa(question="What is the speed of light?")

# See what happened under the hood
dspy.inspect_history(n=1)  # Print the last 1 LM call
```

This prints the full prompt, the LM's response, and token usage.

### Programmatic access

```python
# Access the raw history
for entry in lm.history:
    print(f"Model: {entry['model']}")
    print(f"Prompt tokens: {entry['usage']['prompt_tokens']}")
    print(f"Output: {entry['outputs'][0][:100]}...")
    print()
```

### Per-module history

```python
class MyPipeline(dspy.Module):
    def __init__(self):
        super().__init__()
        self.step1 = dspy.Predict("text -> topic")
        self.step2 = dspy.ChainOfThought("topic -> question")

    def forward(self, text):
        topic = self.step1(text=text).topic
        return self.step2(topic=topic)

pipeline = MyPipeline()
result = pipeline(text="Some text about space")

# Inspect this module's calls specifically
pipeline.inspect_history(n=2)
```

### When to use inspect_history

- **Debugging** unexpected outputs — see what prompt was actually sent
- **Understanding** optimization — see what few-shot demos look like in the prompt
- **Cost tracking** — check token usage per call
- **Prompt engineering** — see how DSPy formats your signatures

---

## Streaming

For interactive applications, you can stream the LM's output token by token instead of waiting for the complete response.

### Basic streaming

```python
import asyncio
import dspy
from dspy.streaming import StreamListener, StreamResponse

dspy.configure(lm=dspy.LM("openai/gpt-4o-mini",
                           api_base="https://models.github.ai/inference/v1",
                           api_key=os.environ["GITHUB_TOKEN"],
                           cache=False))  # Cached results skip streaming

# Wrap any module with streamify, specifying which field to stream
program = dspy.Predict("question -> answer")
stream_program = dspy.streamify(
    program,
    stream_listeners=[StreamListener(signature_field_name="answer")],
)

async def main():
    output = stream_program(question="Explain quantum computing in simple terms.")
    async for chunk in output:
        if isinstance(chunk, StreamResponse):
            print(chunk.chunk, end="", flush=True)
        elif isinstance(chunk, dspy.Prediction):
            print(f"\n\nFinal answer: {chunk.answer}")

asyncio.run(main())
```

> **Note:** When a cached result is found, streaming skips individual tokens and yields only the final `Prediction`. Disable caching with `cache=False` on the LM if you always want to see streaming.

### Stream specific fields

```python
from dspy.streaming import StreamListener, StreamResponse

# Only stream the "answer" field (not reasoning)
program = dspy.ChainOfThought("question -> answer")
listeners = [StreamListener(signature_field_name="answer")]
stream_program = dspy.streamify(program, stream_listeners=listeners)
```

### When to stream

| Scenario | Stream? |
|----------|---------|
| Interactive chat/UI | ✅ Better UX |
| Batch processing | ❌ No benefit |
| Long-form generation | ✅ Show progress |
| Multi-step pipelines | ⚠️ Only stream the final step |

---

## Multi-model strategies

Use different models for different parts of your pipeline:

```python
import dspy

fast_lm = dspy.LM("openai/gpt-4o-mini",
                   api_base="https://models.github.ai/inference/v1",
                   api_key=os.environ["GITHUB_TOKEN"])

strong_lm = dspy.LM("openai/gpt-4o",
                     api_base="https://models.github.ai/inference/v1",
                     api_key=os.environ["GITHUB_TOKEN"])

dspy.configure(lm=fast_lm)  # Default: fast and cheap

class SmartPipeline(dspy.Module):
    def __init__(self):
        super().__init__()
        # Simple classification — fast model is fine
        self.classify = dspy.Predict("text -> category")
        # Complex reasoning — use the stronger model
        self.analyze = dspy.ChainOfThought("text, category -> analysis")

    def forward(self, text):
        category = self.classify(text=text).category
        # Switch to strong model for the hard part
        with dspy.context(lm=strong_lm):
            analysis = self.analyze(text=text, category=category).analysis
        return dspy.Prediction(category=category, analysis=analysis)
```

---

## Best practices

### Program design

1. **Start simple** — `dspy.Predict` first, add `ChainOfThought` only if needed.
2. **One concept per module** — Keep modules focused; compose them for complex pipelines.
3. **Name fields descriptively** — `customer_feedback -> sentiment` beats `x -> y`.
4. **Add `desc=` to ambiguous fields** — Help the LM understand what you want.

### Optimization

5. **Evaluate before optimizing** — Know your baseline first.
6. **Start with BootstrapFewShot** — It's fast and often sufficient.
7. **Use separate train/dev sets** — Never evaluate on training data.
8. **Save optimized programs** — Optimization is expensive; don't redo it.

### Production

9. **Enable caching** in development, consider disabling for unique-input production workloads.
10. **Use `inspect_history`** to debug unexpected outputs.
11. **Version your optimized state** — Commit `.json` files alongside code.
12. **Monitor costs** — Check `lm.history` for token usage.

---

## What's next

You've completed the DSPy guide! Here are your options:

| Next step | Where |
|-----------|-------|
| Build a full RAG pipeline (capstone) | [examples/OptimizedRAGPipeline/](../examples/OptimizedRAGPipeline/) |
| Build a tweet generator (capstone) | [examples/TweetGenerator/](../examples/TweetGenerator/) |
| Browse all recipes | [cookbook/README.md](../cookbook/README.md) |
| Start from the beginning | [docs/00-orientation.md](00-orientation.md) |
