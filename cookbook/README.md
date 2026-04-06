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

### Signatures

| Recipe | Description | Related doc |
|--------|-------------|-------------|
| [signature-inline.py](signature-inline.py) | Inline string signatures | [02-signatures](../docs/02-signatures.md) |
| [signature-class-based.py](signature-class-based.py) | Class-based signatures with fields | [02-signatures](../docs/02-signatures.md) |
| [signature-typed-fields.py](signature-typed-fields.py) | Signatures with Literal, list, dict types | [04-typed-outputs](../docs/04-typed-outputs.md) |
| [signature-field-descriptions.py](signature-field-descriptions.py) | InputField/OutputField with desc= | [02-signatures](../docs/02-signatures.md) |

### Core Modules

| Recipe | Description | Related doc |
|--------|-------------|-------------|
| [predict-basic.py](predict-basic.py) | Basic Predict usage | [03-predict-module](../docs/03-predict-module.md) |
| [chain-of-thought.py](chain-of-thought.py) | ChainOfThought module | [05-reasoning-strategies](../docs/05-reasoning-strategies.md) |
| [program-of-thought.py](program-of-thought.py) | ProgramOfThought module | [05-reasoning-strategies](../docs/05-reasoning-strategies.md) |

### Structured Output

| Recipe | Description | Related doc |
|--------|-------------|-------------|
| [output-literal-enum.py](output-literal-enum.py) | Literal type outputs (classification) | [04-typed-outputs](../docs/04-typed-outputs.md) |
| [output-list.py](output-list.py) | List outputs | [04-typed-outputs](../docs/04-typed-outputs.md) |
| [output-pydantic.py](output-pydantic.py) | Pydantic model outputs | [04-typed-outputs](../docs/04-typed-outputs.md) |
| [output-nested-structures.py](output-nested-structures.py) | Complex nested structured output | [04-typed-outputs](../docs/04-typed-outputs.md) |

### Composition

| Recipe | Description | Related doc |
|--------|-------------|-------------|
| [module-composition.py](module-composition.py) | Composing multiple modules | [06-custom-modules](../docs/06-custom-modules.md) |
| [multi-stage-pipeline.py](multi-stage-pipeline.py) | Multi-step pipelines | [06-custom-modules](../docs/06-custom-modules.md) |
| [module-with-loop.py](module-with-loop.py) | Modules with iteration | [06-custom-modules](../docs/06-custom-modules.md) |
| [react-agent.py](react-agent.py) | ReAct module with tools | [07-retrieval-and-tools](../docs/07-retrieval-and-tools.md) |

### Data & Evaluation

| Recipe | Description | Related doc |
|--------|-------------|-------------|
| [example-objects.py](example-objects.py) | Creating dspy.Example objects | [08-data-and-examples](../docs/08-data-and-examples.md) |
| [write-metric.py](write-metric.py) | Writing metric functions | [09-evaluation](../docs/09-evaluation.md) |
| [evaluate-program.py](evaluate-program.py) | Running dspy.Evaluate | [09-evaluation](../docs/09-evaluation.md) |

### Optimization

| Recipe | Description | Related doc |
|--------|-------------|-------------|
| [optimize-bootstrap-fewshot.py](optimize-bootstrap-fewshot.py) | BootstrapFewShot optimizer | [10-optimization](../docs/10-optimization.md) |
| [optimize-random-search.py](optimize-random-search.py) | BootstrapFewShotWithRandomSearch | [10-optimization](../docs/10-optimization.md) |
| [optimize-mipro.py](optimize-mipro.py) | MIPROv2 optimizer | [10-optimization](../docs/10-optimization.md) |
| [save-load-program.py](save-load-program.py) | Save and load optimized programs | [10-optimization](../docs/10-optimization.md) |

### Validation & Advanced

| Recipe | Description | Related doc |
|--------|-------------|-------------|
| [output-validation.py](output-validation.py) | BestOfN, Refine, manual validation | [12-assertions-constraints](../docs/12-assertions-constraints.md) |
| [caching.py](caching.py) | LM call caching patterns | [13-advanced-patterns](../docs/13-advanced-patterns.md) |
| [streaming.py](streaming.py) | Streaming LM output | [13-advanced-patterns](../docs/13-advanced-patterns.md) |
| [inspect-history.py](inspect-history.py) | Inspecting LM call history | [13-advanced-patterns](../docs/13-advanced-patterns.md) |
