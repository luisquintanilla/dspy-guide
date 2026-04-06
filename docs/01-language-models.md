# Language Models

> **What you'll learn:** How to configure DSPy to talk to a language model — using GitHub Models (free), Azure OpenAI (enterprise), or a local model with Ollama. You'll also learn how to call the LM directly for quick tests.

**Prerequisites:** [00-orientation.md](00-orientation.md)

---

## How DSPy connects to language models

DSPy doesn't call language models directly. Instead, it uses a library called [LiteLLM](https://docs.litellm.ai/) under the hood, which provides a unified interface to 100+ model providers. This means you configure your model *once*, and every DSPy module in your program uses it automatically.

The pattern is always the same:

```python
import dspy

# 1. Create a language model client
lm = dspy.LM("provider/model-name", api_key="...", api_base="...")

# 2. Set it as the global default
dspy.configure(lm=lm)

# 3. All modules now use this LM — no further config needed
```

---

## GitHub Models (recommended — free)

[GitHub Models](https://github.com/marketplace/models) gives you free access to models like GPT-4o-mini, GPT-4o, and others through an OpenAI-compatible API. All you need is a GitHub account and a personal access token.

### Setup

1. Go to [github.com/settings/tokens](https://github.com/settings/tokens) and create a token
2. Set it as an environment variable:

```bash
# Linux / macOS
export GITHUB_TOKEN="your-token-here"

# Windows (PowerShell)
$env:GITHUB_TOKEN = "your-token-here"
```

### Configuration

```python
import os
import dspy

lm = dspy.LM(
    "openai/gpt-4o-mini",
    api_base="https://models.github.ai/inference/v1",
    api_key=os.environ["GITHUB_TOKEN"],
)
dspy.configure(lm=lm)
```

**Why GitHub Models?** It's free, requires no credit card, and uses the same OpenAI-compatible API format that most tutorials and documentation reference. Perfect for learning.

### Available models

| Model | Use case |
|-------|----------|
| `openai/gpt-4o-mini` | Fast, cheap, good for most learning tasks (recommended default) |
| `openai/gpt-4o` | More capable, good for complex reasoning |
| `openai/gpt-4.1-nano` | Fastest, good for high-volume or simple tasks |

See the full list at [github.com/marketplace/models](https://github.com/marketplace/models).

---

## Azure OpenAI (enterprise)

For production workloads, you can use Azure OpenAI with **managed identity** — no API keys to manage.

### Setup

1. Deploy a model in your Azure OpenAI resource
2. Assign the `Cognitive Services OpenAI User` role to your managed identity (or your user account for local dev)
3. Install the Azure identity package:

```bash
uv sync --extra azure
```

### Configuration with managed identity

```python
import dspy
from azure.identity import DefaultAzureCredential, get_bearer_token_provider

token_provider = get_bearer_token_provider(
    DefaultAzureCredential(),
    "https://cognitiveservices.azure.com/.default",
)

lm = dspy.LM(
    "azure/your-deployment-name",
    api_base="https://your-resource.openai.azure.com/",
    api_version="2024-12-01-preview",
    azure_ad_token_provider=token_provider,
)
dspy.configure(lm=lm)
```

**Why managed identity?** No API keys to rotate, no secrets in code or environment variables. `DefaultAzureCredential` automatically uses the best available credential — managed identity in Azure, `az login` locally.

---

## Local models with Ollama

For offline development or privacy-sensitive work, you can run models locally with [Ollama](https://ollama.ai).

### Setup

1. Install Ollama: [ollama.ai/download](https://ollama.ai/download)
2. Pull a model:

```bash
ollama pull llama3.2:3b
```

### Configuration

```python
import dspy

lm = dspy.LM(
    "ollama_chat/llama3.2:3b",
    api_base="http://localhost:11434",
    api_key="",  # Ollama doesn't require a key
)
dspy.configure(lm=lm)
```

> **Note:** Local models are smaller and less capable than cloud models. Some examples in this guide may produce lower-quality results with local models. Start with GitHub Models for learning, then switch to local once you're comfortable.

---

## Calling the LM directly

Before using DSPy modules (which we'll cover in the next docs), you can call the configured LM directly. This is useful for quick tests:

```python
import os
import dspy

lm = dspy.LM(
    "openai/gpt-4o-mini",
    api_base="https://models.github.ai/inference/v1",
    api_key=os.environ["GITHUB_TOKEN"],
)
dspy.configure(lm=lm)

# Call with a simple string
response = lm("What is the capital of France?")
print(response)  # ['The capital of France is Paris.']

# Call with chat messages (OpenAI format)
response = lm(messages=[
    {"role": "user", "content": "What is 2 + 2?"}
])
print(response)  # ['4']
```

The response is always a **list of strings** (one per completion). In most cases, you'll get a single-element list.

> **Note:** Direct LM calls are fine for testing, but idiomatic DSPy uses *modules* (`dspy.Predict`, `dspy.ChainOfThought`, etc.) to invoke the LM. Modules give you structured inputs/outputs, composability, and optimizability. We'll cover modules starting in [03-predict-module.md](03-predict-module.md).

---

## Switching models at runtime

DSPy lets you temporarily swap models using a context manager:

```python
import dspy

default_lm = dspy.LM("openai/gpt-4o-mini", ...)
powerful_lm = dspy.LM("openai/gpt-4o", ...)

dspy.configure(lm=default_lm)

# Most of your program uses gpt-4o-mini
result = my_simple_module(input="...")

# But this one critical step uses gpt-4o
with dspy.context(lm=powerful_lm):
    result = my_complex_module(input="...")
```

This is powerful for cost optimization — use a small, fast model for simple tasks and a larger model only where you need it.

---

## Configuration reference

| Parameter | Description | Example |
|-----------|-------------|---------|
| `model` | Provider/model identifier (LiteLLM format) | `"openai/gpt-4o-mini"` |
| `api_base` | API endpoint URL | `"https://models.github.ai/inference/v1"` |
| `api_key` | Authentication key | `os.environ["GITHUB_TOKEN"]` |
| `api_version` | API version (Azure only) | `"2024-12-01-preview"` |
| `azure_ad_token_provider` | Token provider callable (Azure managed identity) | `get_bearer_token_provider(...)` |
| `temperature` | Randomness (0.0 = deterministic, 1.0 = creative) | `0.7` |
| `max_tokens` | Maximum response length | `1000` |

---

## What's next

| Next step | Where |
|-----------|-------|
| Learn how signatures define tasks | [02-signatures.md](02-signatures.md) |
| Run a cookbook recipe now | [cookbook/configure-github-models.py](../cookbook/configure-github-models.py) |
| See the hello-dspy example | [examples/01-hello-dspy.py](../examples/01-hello-dspy.py) |
