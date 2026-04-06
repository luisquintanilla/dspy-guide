# Orientation

> **What you'll learn:** What language models are, how to call one from Python the manual way, why that approach falls apart at scale, and how DSPy fixes every one of those problems.

---

## What is a language model?

A **language model (LM)** is a program that takes text as input and produces text as output. You've likely used one through ChatGPT, Copilot, or a similar chat interface. Under the hood, the interaction is simple:

```
You send:    "What is the capital of France?"
Model sends: "The capital of France is Paris."
```

Language models are powerful because they can follow instructions, extract information, reason about problems, classify text, generate content, and much more — all through natural language. But to use them *programmatically* (in your code, in your applications), you need to call them through an API.

That's where things get interesting — and where things get painful.

---

## Your first LM call — the manual way

Let's call a language model from Python using the OpenAI SDK. We'll use **GitHub Models**, which gives you free access to models like GPT-4o-mini with just a GitHub account.

### Setup

```bash
uv add openai
```

Set your GitHub token as an environment variable:

```bash
# Linux / macOS
export GITHUB_TOKEN="your-github-token-here"

# Windows (PowerShell)
$env:GITHUB_TOKEN = "your-github-token-here"
```

### The raw API call

```python
import os
from openai import OpenAI

# Connect to GitHub Models (free, OpenAI-compatible endpoint)
client = OpenAI(
    base_url="https://models.github.ai/inference/v1",
    api_key=os.environ["GITHUB_TOKEN"],
)

# Ask the model a question
response = client.chat.completions.create(
    model="openai/gpt-4o-mini",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the capital of France?"},
    ],
)

# Extract the answer
answer = response.choices[0].message.content
print(answer)  # "The capital of France is Paris."
```

That works! You sent a prompt, got a response, and printed it. If this is all you ever need, you could stop here.

But it won't be.

---

## The problems with manual prompting

As soon as you try to build anything real, the "just write a prompt" approach starts falling apart. Here are the problems you'll hit:

### Problem 1: Prompts are brittle strings

Your entire program's behavior is controlled by a string you wrote by hand. Change a word, and the output changes unpredictably. There's no type safety, no compiler, no linter — just hope.

```python
# Version 1 — works great
prompt = "Classify the sentiment of this text as positive, negative, or neutral: {text}"

# Version 2 — oops, now the model returns "Positive" instead of "positive"
prompt = "What is the sentiment of this text? Options: positive, negative, neutral. Text: {text}"

# Version 3 — someone on the team "improved" it and now it sometimes returns explanations
prompt = "Analyze the following text and determine its sentiment (positive/negative/neutral): {text}"
```

### Problem 2: Output parsing is fragile

You need structured data, but the model returns free-form text. So you write parsing code. And retry logic. And validation. And it still breaks.

```python
import json

prompt = f"""Extract the person's name and age from this text as JSON.
Text: "Alice is 30 years old and lives in Seattle."
Return ONLY valid JSON like: {{"name": "...", "age": ...}}"""

response = client.chat.completions.create(
    model="openai/gpt-4o-mini",
    messages=[{"role": "user", "content": prompt}],
)

raw = response.choices[0].message.content

# Hope it's valid JSON...
try:
    data = json.loads(raw)
except json.JSONDecodeError:
    # The model wrapped it in ```json ... ``` again
    # Or added "Here's the JSON:" before it
    # Or returned something else entirely
    pass
```

### Problem 3: No systematic way to improve

How do you make your prompts better? Trial and error. You tweak the wording, test a few examples, and hope. There's no equivalent of "run the test suite" or "compile with optimizations."

```python
# Attempt 1: Too vague
prompt = "Summarize this article."

# Attempt 2: Better but still hit or miss
prompt = "Summarize this article in 2-3 sentences. Be concise and factual."

# Attempt 3: Added examples manually — is this actually better? Who knows?
prompt = """Summarize this article in 2-3 sentences. Be concise and factual.

Example:
Article: [300 words about climate change]
Summary: Global temperatures rose 1.1°C since pre-industrial times...

Now summarize this article:
{article}"""
```

### Problem 4: Changing models breaks everything

Your prompts are tuned for one specific model. Switch from GPT-4o to Claude, or even from GPT-4o to GPT-4o-mini, and everything shifts. Prompts that worked perfectly now produce garbage.

### Problem 5: Multi-step flows become spaghetti

Real applications need multiple LM calls that feed into each other. Without structure, this becomes unmanageable:

```python
# Step 1: Extract entities
entities_response = client.chat.completions.create(...)
entities = parse_entities(entities_response)  # custom parsing

# Step 2: Look up context for each entity
context = []
for entity in entities:
    ctx = search_database(entity)
    context.append(ctx)

# Step 3: Generate answer using context
answer_response = client.chat.completions.create(
    messages=[{
        "role": "user",
        "content": f"Given this context: {context}\n\nAnswer: {question}"
    }]
)
# More custom parsing...
```

Every step has its own prompt string, its own parsing logic, its own failure modes. And you can't optimize any of it systematically.

---

## Enter DSPy

**DSPy** (Declarative Self-improving Python) is a framework that solves every one of these problems. Its core insight:

> **Program your language models with structured code, not brittle prompt strings.**

Here's the same "capital of France" example, but with DSPy:

```python
import dspy

# Configure once — swap models by changing this one line
lm = dspy.LM(
    "openai/gpt-4o-mini",
    api_base="https://models.github.ai/inference/v1",
    api_key=os.environ["GITHUB_TOKEN"],
)
dspy.configure(lm=lm)

# Define WHAT you want (a signature), not HOW to prompt for it
qa = dspy.Predict("question -> answer")

# Call it
result = qa(question="What is the capital of France?")
print(result.answer)  # "Paris"
```

That's cleaner, but the real power shows up as complexity grows.

### The three core ideas

**1. Signatures** — Declare *what* the LM should do, not *how* to prompt it.

```python
# Instead of writing a prompt string, you declare input → output
"question -> answer"                          # inline signature
"document -> summary"                         # summarization
"text -> sentiment: Literal['pos','neg']"     # classification with typed output
```

**2. Modules** — Composable building blocks that invoke the LM with a strategy.

```python
dspy.Predict(sig)          # Basic: just call the LM
dspy.ChainOfThought(sig)   # Adds step-by-step reasoning automatically
dspy.ReAct(sig, tools=...) # Agent that reasons and uses tools
```

**3. Optimizers** — Algorithms that automatically improve your program's prompts and examples.

```python
optimizer = dspy.BootstrapFewShot(metric=my_metric)
optimized_program = optimizer.compile(my_program, trainset=my_data)
# Your prompts just got better — automatically
```

### The mental model

Think of DSPy like a **compiler for LM programs**:

```
Traditional approach:     You write prompts → hope they work → tweak by hand
DSPy approach:            You write program logic → DSPy compiles it → prompts generated for you
```

Just as a C compiler turns high-level code into optimized machine instructions, DSPy turns your high-level program (Signatures + Modules) into optimized prompts for your specific LM and task.

---

## Setting up DSPy

### Install

```bash
# Recommended: use uv (fast Python package manager)
uv sync

# Alternative: use pip
pip install dspy
```

### Get a GitHub Token

1. Go to [github.com/settings/tokens](https://github.com/settings/tokens)
2. Create a personal access token
3. Set it as an environment variable:

```bash
# Linux / macOS
export GITHUB_TOKEN="your-token-here"

# Windows (PowerShell)
$env:GITHUB_TOKEN = "your-token-here"
```

### Verify it works

```bash
uv run python examples/01-hello-dspy.py
```

---

## Side-by-side: manual vs. DSPy

Here's what the same classification task looks like with both approaches:

### Manual (raw OpenAI SDK)

```python
import json
from openai import OpenAI

client = OpenAI(
    base_url="https://models.github.ai/inference/v1",
    api_key=os.environ["GITHUB_TOKEN"],
)

def classify_sentiment(text):
    response = client.chat.completions.create(
        model="openai/gpt-4o-mini",
        messages=[{
            "role": "user",
            "content": f'Classify the sentiment of this text as exactly one of: '
                       f'"positive", "negative", "neutral".\n\n'
                       f'Text: {text}\n\n'
                       f'Return ONLY the label, nothing else.'
        }],
    )
    raw = response.choices[0].message.content.strip().lower()
    if raw not in ("positive", "negative", "neutral"):
        raise ValueError(f"Unexpected output: {raw}")
    return raw

# Fingers crossed...
label = classify_sentiment("This book was amazing!")
```

### DSPy

```python
from typing import Literal
import dspy

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)

classify = dspy.Predict("text -> sentiment: Literal['positive', 'negative', 'neutral']")

result = classify(text="This book was amazing!")
print(result.sentiment)  # "positive" — guaranteed to be one of the three options
```

No prompt engineering. No parsing. No validation. No retry logic. And later, when you have training data, you can *optimize* this program to be even more accurate — automatically.

---

## What's next

| Next step | Where |
|-----------|-------|
| Configure your language model (GitHub Models, Azure OpenAI, or local) | [01-language-models.md](01-language-models.md) |
| Learn how signatures define tasks | [02-signatures.md](02-signatures.md) |
| Run your first DSPy program | [examples/01-hello-dspy.py](../examples/01-hello-dspy.py) |
| Jump straight to a cookbook recipe | [cookbook/](../cookbook/) |
