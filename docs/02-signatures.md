# Signatures

> **What you'll learn:** How to define tasks for language models using DSPy signatures — the declarative way to specify inputs and outputs without writing prompt strings.

**Prerequisites:** [00-orientation.md](00-orientation.md), [01-language-models.md](01-language-models.md)

---

## What is a signature?

A **signature** is DSPy's way of saying "here's what I want the LM to do" without specifying *how* to prompt it. It declares the **input fields** and **output fields** of a task.

Think of it like a function signature in programming:

```python
# Python function signature: declares inputs and return type
def translate(text: str, language: str) -> str: ...

# DSPy signature: declares inputs and outputs for an LM task
"text, language -> translation"
```

The key difference: with a Python function, *you* write the implementation. With a DSPy signature, *DSPy* figures out how to prompt the LM to produce the outputs from the inputs.

---

## Inline signatures (string form)

The simplest way to define a signature is as a string with `->` separating inputs from outputs:

```python
import dspy

# One input, one output
"question -> answer"

# Multiple inputs
"context, question -> answer"

# Multiple outputs
"text -> summary, keywords"
```

Use inline signatures when the field names are self-explanatory:

```python
qa = dspy.Predict("question -> answer")
result = qa(question="What is photosynthesis?")
print(result.answer)
```

### How field names matter

DSPy uses field names as semantic hints. Descriptive names lead to better results:

```python
# Vague — the LM has little context about what you want
"input -> output"

# Clear — the LM understands you want a concise summary
"article -> summary"

# Very clear — the field names guide the LM's behavior
"long_document -> one_paragraph_summary"
```

---

## Class-based signatures

For more control, define a signature as a Python class. This lets you add **descriptions**, **types**, and **constraints** to each field.

```python
import dspy


class Summarize(dspy.Signature):
    """Summarize the given text in 2-3 sentences."""

    text: str = dspy.InputField(desc="The text to summarize")
    summary: str = dspy.OutputField(desc="A concise 2-3 sentence summary")
```

Use it just like an inline signature:

```python
summarizer = dspy.Predict(Summarize)
result = summarizer(text="DSPy is a framework for programming language models...")
print(result.summary)
```

### Why class-based?

| Feature | Inline | Class-based |
|---------|--------|-------------|
| Quick prototyping | ✅ | |
| Field descriptions | ❌ | ✅ |
| Typed outputs | Limited | ✅ |
| Docstring as task instruction | ❌ | ✅ |
| Reusable across modules | Awkward | ✅ |

**Rule of thumb:** Start with inline signatures for exploration. Switch to class-based when you need descriptions, types, or reuse.

---

## The docstring is your task instruction

In a class-based signature, the **docstring** tells the LM what the overall task is. This is the one place where you *do* write natural language — but it's structured and intentional, not a fragile prompt string.

```python
class Translate(dspy.Signature):
    """Translate the text to the target language. Preserve tone and meaning."""

    text: str = dspy.InputField()
    language: str = dspy.InputField(desc="Target language, e.g. 'Spanish'")
    translation: str = dspy.OutputField()
```

The docstring becomes part of the prompt DSPy generates, but you never see or manage that prompt directly.

---

## Field descriptions with `desc=`

Use the `desc` parameter to give the LM more context about what a field means:

```python
class ExtractContact(dspy.Signature):
    """Extract contact information from the given text."""

    text: str = dspy.InputField(desc="Raw text that may contain names, emails, and phone numbers")
    name: str = dspy.OutputField(desc="The person's full name")
    email: str = dspy.OutputField(desc="Email address, or 'not found' if absent")
    phone: str = dspy.OutputField(desc="Phone number, or 'not found' if absent")
```

Descriptions are especially useful when field names alone are ambiguous (e.g., `score` could mean many things).

---

## Multiple inputs and outputs

Signatures can have any number of inputs and outputs:

```python
# Inline: multiple inputs and outputs separated by commas
"context, question, persona -> answer, confidence"

# Class-based
class AnalyzeReview(dspy.Signature):
    """Analyze a product review."""

    review_text: str = dspy.InputField()
    product_name: str = dspy.InputField()
    sentiment: str = dspy.OutputField(desc="positive, negative, or neutral")
    key_points: str = dspy.OutputField(desc="Main points raised in the review")
    recommendation: str = dspy.OutputField(desc="Whether the reviewer recommends the product")
```

---

## Signatures and the prompt

You might wonder: "If I'm not writing the prompt, what prompt does the LM actually see?"

DSPy generates the prompt automatically from your signature. You can inspect it later (see [cookbook/inspect-history.py](../cookbook/inspect-history.py)), but you don't need to manage it. The generated prompt includes:

1. The task description (from the docstring)
2. Field names and descriptions
3. Any examples (added by optimizers — see [10-optimization.md](10-optimization.md))
4. The actual input values

This is the core insight: **signatures separate the *what* from the *how***, letting DSPy (and its optimizers) handle prompt construction.

---

## Common signature patterns

| Task | Signature |
|------|-----------|
| Question answering | `"question -> answer"` |
| Summarization | `"document -> summary"` |
| Translation | `"text, language -> translation"` |
| Classification | `"text -> label"` |
| Extraction | `"text -> entities"` |
| Generation | `"topic, tone -> content"` |
| Code generation | `"description -> code"` |
| Comparison | `"text_a, text_b -> similarity, explanation"` |

---

## What's next

| Next step | Where |
|-----------|-------|
| Use signatures with `dspy.Predict` to call the LM | [03-predict-module.md](03-predict-module.md) |
| Add typed outputs (Literal, list, Pydantic) | [04-typed-outputs.md](04-typed-outputs.md) |
| Try inline signatures | [cookbook/signature-inline.py](../cookbook/signature-inline.py) |
| Try class-based signatures | [cookbook/signature-class-based.py](../cookbook/signature-class-based.py) |
