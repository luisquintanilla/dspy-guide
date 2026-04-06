# Typed Outputs

> **What you'll learn:** How to constrain DSPy outputs to specific types — Literal values, lists, dicts, and Pydantic models — so you get structured, predictable data from the LM instead of free-form text.

**Prerequisites:** [02-signatures.md](02-signatures.md), [03-predict-module.md](03-predict-module.md)

---

## The problem with untyped outputs

By default, signature outputs are strings. The LM can return anything:

```python
classify = dspy.Predict("text -> sentiment")
result = classify(text="I loved this book!")
print(result.sentiment)  # "positive" — but sometimes "Positive", "POSITIVE", or "The sentiment is positive"
```

This is fragile. If your downstream code expects exactly `"positive"`, `"negative"`, or `"neutral"`, free-form strings will break it.

**DSPy solves this** by letting you declare typed output fields. DSPy then parses and validates the LM's response to match your type — automatically.

---

## Literal types (constrained choices)

Use `Literal` to restrict an output to a fixed set of values:

```python
from typing import Literal
import dspy

classify = dspy.Predict("text -> sentiment: Literal['positive', 'negative', 'neutral']")
result = classify(text="I loved this book!")
print(result.sentiment)  # "positive" — guaranteed to be one of the three options
```

### With class-based signatures

```python
from typing import Literal
import dspy


class ClassifySentiment(dspy.Signature):
    """Classify the sentiment of the given text."""

    text: str = dspy.InputField()
    sentiment: Literal["positive", "negative", "neutral"] = dspy.OutputField()
```

Literal types are ideal for **classification tasks** — anytime you need the output to be one of a known set of values.

---

## List outputs

Use `list` to get a collection of items:

```python
import dspy

extract = dspy.Predict("text -> keywords: list[str]")
result = extract(text="Python is a versatile programming language used in web development, "
                      "data science, and artificial intelligence.")
print(result.keywords)  # ['Python', 'programming', 'web development', 'data science', 'artificial intelligence']
```

Each element is a string. You get a real Python list, not a comma-separated string.

---

## Numeric outputs

Use `int` or `float` for numeric answers:

```python
import dspy

math = dspy.Predict("question -> answer: float")
result = math(question="What is the probability of rolling a 6 on a standard die?")
print(result.answer)  # 0.1667 (approximately)
print(type(result.answer))  # <class 'float'>
```

---

## Bool outputs

Use `bool` for yes/no decisions:

```python
import dspy

check = dspy.Predict("claim, evidence -> is_supported: bool")
result = check(
    claim="The Earth is flat.",
    evidence="NASA satellite imagery shows the Earth is an oblate spheroid."
)
print(result.is_supported)  # False
```

---

## Dict outputs

Use `dict` for key-value data:

```python
import dspy

extract = dspy.Predict("text -> entities: dict[str, str]")
result = extract(text="Tim Cook is the CEO of Apple Inc., headquartered in Cupertino.")
print(result.entities)
# {'Tim Cook': 'Person', 'Apple Inc.': 'Organization', 'Cupertino': 'Location'}
```

---

## List of dicts

Combine types for more complex structures:

```python
import dspy

extract = dspy.Predict("text -> people: list[dict[str, str]]")
result = extract(
    text="Alice (age 30, engineer) and Bob (age 25, designer) work at Acme Corp."
)
print(result.people)
# [{'name': 'Alice', 'age': '30', 'role': 'engineer'},
#  {'name': 'Bob', 'age': '25', 'role': 'designer'}]
```

---

## Pydantic models (recommended for complex structures)

For full control over output structure, use [Pydantic](https://docs.pydantic.dev/) models:

```python
from pydantic import BaseModel, Field
import dspy


class ContactInfo(BaseModel):
    name: str = Field(description="Full name")
    email: str = Field(description="Email address")
    company: str = Field(description="Company name")


class ExtractContact(dspy.Signature):
    """Extract contact information from the given text."""

    text: str = dspy.InputField()
    contact: ContactInfo = dspy.OutputField()


extractor = dspy.Predict(ExtractContact)
result = extractor(text="Reach out to Jane Smith at jane@acme.com. She's the VP of Engineering at Acme Corp.")

print(result.contact.name)     # "Jane Smith"
print(result.contact.email)    # "jane@acme.com"
print(result.contact.company)  # "Acme Corp"
print(type(result.contact))    # <class 'ContactInfo'>
```

Pydantic models give you:
- **Validation** — fields are type-checked automatically
- **Nesting** — models can contain other models
- **Defaults** — fields can have default values
- **Descriptions** — `Field(description=...)` guides the LM

---

## Choosing the right type

| You need... | Use | Example |
|-------------|-----|---------|
| One of N choices | `Literal["a", "b", "c"]` | Classification, yes/no |
| A number | `int` or `float` | Scores, probabilities, counts |
| A yes/no | `bool` | Fact checking, eligibility |
| A list of items | `list[str]` | Keywords, entities, steps |
| Key-value pairs | `dict[str, str]` | Simple extraction |
| Complex structured data | Pydantic `BaseModel` | Contacts, records, API payloads |
| Free-form text | `str` (default) | Summaries, explanations, prose |

---

## What's next

| Next step | Where |
|-----------|-------|
| Add reasoning (chain-of-thought) before outputs | [05-reasoning-strategies.md](05-reasoning-strategies.md) |
| Compose modules into programs | [06-custom-modules.md](06-custom-modules.md) |
| Try classification with Literal | [cookbook/output-literal-enum.py](../cookbook/output-literal-enum.py) |
| Try Pydantic outputs | [cookbook/output-pydantic.py](../cookbook/output-pydantic.py) |
