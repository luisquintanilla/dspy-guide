# The Predict Module

> **What you'll learn:** How to use `dspy.Predict` — the most basic DSPy module — to invoke a language model with a signature, and how to work with the `Prediction` objects it returns.

**Prerequisites:** [02-signatures.md](02-signatures.md)

---

## What is a module?

In DSPy, a **module** is a component that takes inputs and produces outputs by calling a language model. Modules are the building blocks of DSPy programs.

`dspy.Predict` is the simplest module. It takes a signature and calls the LM to produce the outputs. No added reasoning, no tools, no extra steps — just a clean LM call.

```python
import os
import dspy

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)

# Create a Predict module with a signature
qa = dspy.Predict("question -> answer")

# Call it
result = qa(question="What is the speed of light?")
print(result.answer)
```

---

## Creating a Predict module

You can create `Predict` with either an inline or class-based signature:

```python
# Inline signature
summarizer = dspy.Predict("document -> summary")

# Class-based signature
class Summarize(dspy.Signature):
    """Summarize in 2-3 sentences."""
    document: str = dspy.InputField()
    summary: str = dspy.OutputField()

summarizer = dspy.Predict(Summarize)
```

Both work identically. The module is now ready to call.

---

## Calling a module

Pass the input fields as keyword arguments:

```python
# Single input
result = qa(question="What is DNA?")

# Multiple inputs
translate = dspy.Predict("text, language -> translation")
result = translate(text="Hello, world!", language="Spanish")
print(result.translation)  # "¡Hola, mundo!"
```

**Important:** The keyword argument names must match the input field names in the signature.

---

## The Prediction object

Every module call returns a `dspy.Prediction` object. Access outputs as attributes:

```python
result = qa(question="Who painted the Mona Lisa?")

# Access the output field by name
print(result.answer)  # "Leonardo da Vinci"

# Prediction objects print nicely
print(result)
# Prediction(
#     answer='Leonardo da Vinci'
# )
```

### Multiple outputs

If your signature has multiple outputs, they're all on the Prediction:

```python
analyzer = dspy.Predict("text -> sentiment, confidence")
result = analyzer(text="This movie was absolutely terrible.")

print(result.sentiment)   # "negative"
print(result.confidence)  # "high"
```

### Accessing all fields

```python
# Get all output fields as a dict
print(result.toDict())

# Check what fields are available
print(result.keys())
```

---

## Predict with class-based signatures

Class-based signatures shine when you need descriptions and structure:

```python
class MovieReview(dspy.Signature):
    """Analyze a movie review and extract structured information."""

    review: str = dspy.InputField(desc="A movie review written by a viewer")
    movie_title: str = dspy.OutputField(desc="The title of the movie being reviewed")
    rating: str = dspy.OutputField(desc="Rating from 1-5 stars")
    would_recommend: str = dspy.OutputField(desc="yes or no")

reviewer = dspy.Predict(MovieReview)
result = reviewer(review="I just saw Inception and it blew my mind! The layers of dreams "
                         "were incredibly well done. Nolan is a genius. Must watch!")

print(f"Movie: {result.movie_title}")
print(f"Rating: {result.rating}")
print(f"Recommend: {result.would_recommend}")
```

---

## What Predict does NOT do

`Predict` is intentionally simple. It does **not**:

- Add chain-of-thought reasoning (use `dspy.ChainOfThought` for that)
- Use tools or external APIs (use `dspy.ReAct` for that)
- Generate and execute code (use `dspy.ProgramOfThought` for that)
- Retry on failure or validate outputs (use `dspy.BestOfN` / `dspy.Refine` for that)

Think of `Predict` as the atom — the smallest useful unit. Other modules build on it by adding strategies around the core LM call.

---

## Multiple Predict modules in one program

You can create multiple `Predict` modules and use them together:

```python
# Step 1: Extract the topic
topic_extractor = dspy.Predict("text -> topic")

# Step 2: Generate a question about the topic
question_maker = dspy.Predict("topic -> question")

# Use them in sequence
text = "The James Webb Space Telescope captured stunning images of distant galaxies."
step1 = topic_extractor(text=text)
step2 = question_maker(topic=step1.topic)

print(f"Topic: {step1.topic}")
print(f"Question: {step2.question}")
```

This manual chaining works, but it's not yet composable or optimizable. In [06-custom-modules.md](06-custom-modules.md), you'll learn to wrap this into a single `dspy.Module` that DSPy can optimize as a unit.

---

## What's next

| Next step | Where |
|-----------|-------|
| Add typed outputs (Literal, list, Pydantic) | [04-typed-outputs.md](04-typed-outputs.md) |
| Add reasoning with ChainOfThought | [05-reasoning-strategies.md](05-reasoning-strategies.md) |
| Try it now | [cookbook/predict-basic.py](../cookbook/predict-basic.py) |
