# Cookbook

Self-contained, copy-paste-ready Python scripts. Each file demonstrates **one** operation and runs independently.

## How to run

```bash
uv run python cookbook/<file>.py
```

## Prerequisites

All recipes expect a `GITHUB_TOKEN` environment variable (for GitHub Models). See [docs/01-language-models.md](../docs/01-language-models.md) for setup.

## Index

### LM Configuration

| Recipe | Description | Related doc |
|--------|-------------|-------------|
| [configure-github-models.py](configure-github-models.py) | Configure GitHub Models (free, default) | [01-language-models](../docs/01-language-models.md) |
| [configure-azure-openai.py](configure-azure-openai.py) | Configure Azure OpenAI with managed identity | [01-language-models](../docs/01-language-models.md) |
| [configure-local-ollama.py](configure-local-ollama.py) | Configure local Ollama models | [01-language-models](../docs/01-language-models.md) |
| [call-lm-directly.py](call-lm-directly.py) | Call the LM without modules | [01-language-models](../docs/01-language-models.md) |
