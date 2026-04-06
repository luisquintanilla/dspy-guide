# Custom Modules

> **What you'll learn:** How to build reusable, composable programs by subclassing `dspy.Module` — wrapping multiple predictors into a single unit that DSPy can optimize as a whole.

**Prerequisites:** [03-predict-module.md](03-predict-module.md), [05-reasoning-strategies.md](05-reasoning-strategies.md)

---

## Why modules?

In [03-predict-module.md](03-predict-module.md), we chained two `Predict` calls manually:

```python
import dspy

topic_extractor = dspy.Predict("text -> topic")
question_maker = dspy.Predict("topic -> question")

text = "The James Webb Space Telescope captured images of distant galaxies."
step1 = topic_extractor(text=text)
step2 = question_maker(topic=step1.topic)
```

This works, but has problems:

1. **Not reusable** — it's loose code, not a callable unit.
2. **Not optimizable** — DSPy's optimizers can't find or tune these predictors as a group.
3. **Not composable** — you can't nest this inside a bigger pipeline easily.

The solution: wrap multi-step logic into a **`dspy.Module`**.

---

## The Module pattern

Every custom module follows the same two-method pattern:

```python
class MyModule(dspy.Module):
    def __init__(self):
        super().__init__()
        # Declare sub-modules here (Predict, ChainOfThought, other Modules)
        self.step1 = dspy.Predict("text -> topic")
        self.step2 = dspy.Predict("topic -> question")

    def forward(self, text):
        # Wire them together here
        topic = self.step1(text=text).topic
        question = self.step2(topic=topic).question
        return dspy.Prediction(topic=topic, question=question)
```

**Rules:**

| Rule | Why |
|------|-----|
| Inherit from `dspy.Module` | Gives you auto-discovery, save/load, and optimizer support |
| Call `super().__init__()` | Initializes the module system |
| Assign sub-modules to `self.*` in `__init__` | DSPy auto-discovers them (more on this below) |
| Implement `forward()` | This is where your logic lives |
| Call the module with `module(...)`, not `module.forward(...)` | `__call__` adds tracking, callbacks, and history |
| Return a `dspy.Prediction` | Standard result container |

---

## A complete example: TopicQuestionGenerator

```python
import os
import dspy

class TopicQuestionGenerator(dspy.Module):
    """Extract a topic from text, then generate a question about it."""

    def __init__(self):
        super().__init__()
        self.extract_topic = dspy.Predict("text -> topic")
        self.generate_question = dspy.ChainOfThought("topic -> question")

    def forward(self, text):
        topic = self.extract_topic(text=text).topic
        question = self.generate_question(topic=topic).question
        return dspy.Prediction(topic=topic, question=question)


# Use it
dspy.configure(lm=dspy.LM("openai/gpt-4o-mini",
                           api_base="https://models.github.ai/inference/v1",
                           api_key=os.environ["GITHUB_TOKEN"]))

generator = TopicQuestionGenerator()
result = generator(text="Photosynthesis converts sunlight into chemical energy in plants.")
print(f"Topic: {result.topic}")
print(f"Question: {result.question}")
```

Notice what changed compared to loose code:

- `TopicQuestionGenerator` is a **reusable class** you can instantiate anywhere.
- DSPy's optimizers can **find and tune** both the topic extractor and the question generator.
- You can **nest** this module inside an even bigger module.

---

## Auto-discovery: why `self.*` matters

When you assign a predictor or module to `self.something` in `__init__`, DSPy **automatically discovers it**. This is how optimizers know which predictors to tune.

```python
class MyModule(dspy.Module):
    def __init__(self):
        super().__init__()
        self.qa = dspy.ChainOfThought("question -> answer")       # ✅ Discovered
        self.summarizer = dspy.Predict("text -> summary")          # ✅ Discovered
        self.sub_pipeline = AnotherModule()                        # ✅ Discovered (recursive)
        self.agents = [dspy.Predict("q -> a") for _ in range(3)]   # ✅ Discovered (lists)
        self.strategies = {"fast": dspy.Predict("q -> a")}         # ✅ Discovered (dicts)

        self.threshold = 0.8                                        # ❌ Not a module — ignored
        self.name = "my-module"                                     # ❌ Not a module — ignored
```

You can inspect what DSPy found:

```python
module = MyModule()
for name, predictor in module.named_predictors():
    print(f"  {name}: {predictor}")
```

**Key insight:** You never need to register modules manually. Just assign them to `self.*` and DSPy handles the rest.

---

## Composition: modules inside modules

The real power of `dspy.Module` is that modules can contain other modules. DSPy discovers them recursively.

```python
class Summarizer(dspy.Module):
    """Summarize text in a single sentence."""

    def __init__(self):
        super().__init__()
        self.summarize = dspy.Predict("text -> summary")

    def forward(self, text):
        return self.summarize(text=text)


class SummarizeAndQuestion(dspy.Module):
    """Summarize text, then ask a question about the summary."""

    def __init__(self):
        super().__init__()
        self.summarizer = Summarizer()  # Module inside a module
        self.questioner = dspy.ChainOfThought("summary -> question")

    def forward(self, text):
        summary = self.summarizer(text=text).summary
        question = self.questioner(summary=summary).question
        return dspy.Prediction(summary=summary, question=question)
```

When an optimizer compiles `SummarizeAndQuestion`, it finds **all** predictors — including the one inside `Summarizer`.

---

## Multi-step pipeline pattern

For pipelines with many steps, the pattern stays the same — just add more sub-modules:

```python
class ContentPipeline(dspy.Module):
    """Extract entities, classify sentiment, generate a summary."""

    def __init__(self):
        super().__init__()
        self.extract = dspy.Predict("text -> entities: list[str]")
        self.classify = dspy.Predict("text -> sentiment: Literal['positive', 'negative', 'neutral']")
        self.summarize = dspy.ChainOfThought("text, entities, sentiment -> summary")

    def forward(self, text):
        entities = self.extract(text=text).entities
        sentiment = self.classify(text=text).sentiment
        summary = self.summarize(
            text=text,
            entities=entities,
            sentiment=sentiment
        ).summary
        return dspy.Prediction(
            entities=entities,
            sentiment=sentiment,
            summary=summary
        )
```

**Pattern:** Each step's output feeds into later steps. The module wires them together, and the caller only sees `pipeline(text=...)`.

---

## Conditional logic and loops

`forward()` is regular Python — you can use `if`, `for`, `while`, anything:

```python
class IterativeRefiner(dspy.Module):
    """Generate an answer, then iteratively refine it."""

    def __init__(self, max_iterations=3):
        super().__init__()
        self.max_iterations = max_iterations
        self.generate = dspy.ChainOfThought("question -> answer")
        self.critique = dspy.Predict("question, answer -> critique, needs_improvement: bool")
        self.refine = dspy.ChainOfThought("question, answer, critique -> improved_answer")

    def forward(self, question):
        # Initial generation
        result = self.generate(question=question)
        answer = result.answer

        # Iterative refinement loop
        for i in range(self.max_iterations):
            feedback = self.critique(question=question, answer=answer)
            if not feedback.needs_improvement:
                break
            refined = self.refine(
                question=question,
                answer=answer,
                critique=feedback.critique
            )
            answer = refined.improved_answer

        return dspy.Prediction(answer=answer)
```

**Important:** DSPy discovers `self.generate`, `self.critique`, and `self.refine` — all three get optimized, even though `refine` might only be called sometimes.

---

## Returning Prediction objects

`forward()` should return a `dspy.Prediction`. You can construct one from keyword arguments:

```python
# From a single predictor result (already a Prediction)
return self.qa(question=question)

# Building a custom Prediction from multiple fields
return dspy.Prediction(
    answer=answer,
    confidence=confidence,
    sources=sources
)
```

`Prediction` objects behave like dictionaries:

```python
result = module(question="What is gravity?")
print(result.answer)           # Attribute access
print(result["answer"])        # Dictionary access
for key, value in result.items():
    print(f"{key}: {value}")
```

---

## Common mistakes

| Mistake | Fix |
|---------|-----|
| Calling `module.forward(...)` directly | Use `module(...)` — `__call__` adds tracking |
| Forgetting `super().__init__()` | Always call it first in `__init__` |
| Creating predictors inside `forward()` | Create them in `__init__` — `forward()` should only *call* them |
| Not assigning to `self.*` | Local variables aren't discovered — use `self.predictor = ...` |

---

## What's next

| Next step | Where |
|-----------|-------|
| Add retrieval and tools | [07-retrieval-and-tools.md](07-retrieval-and-tools.md) |
| Try composing modules | [cookbook/module-composition.py](../cookbook/module-composition.py) |
| Build a multi-stage pipeline | [cookbook/multi-stage-pipeline.py](../cookbook/multi-stage-pipeline.py) |
| See a module with loops | [cookbook/module-with-loop.py](../cookbook/module-with-loop.py) |
