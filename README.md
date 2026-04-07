# DSPy — The Complete Guide

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/luisquintanilla/dspy-guide?quickstart=1)

A practical, progressive guide to [DSPy](https://dspy.ai) — the framework for **programming**, not prompting, language models. Built for developers, newcomers, and AI coding assistants.

## Quickstart

**Option 1 — Codespaces (zero install):** Click the badge above. Once the container starts, open a terminal and run:

```bash
uv run python examples/01-hello-dspy.py
```

**Option 2 — Local with [uv](https://docs.astral.sh/uv/) (recommended):**

```bash
uv sync
winget install DenoLand.Deno   # Windows (for ProgramOfThought)
# or: curl -fsSL https://deno.land/install.sh | sh   # macOS/Linux
uv run python examples/01-hello-dspy.py
```

**Option 3 — Local with pip:**

```bash
pip install -r requirements.txt
winget install DenoLand.Deno   # Windows (for ProgramOfThought)
# or: curl -fsSL https://deno.land/install.sh | sh   # macOS/Linux
python examples/01-hello-dspy.py
```

## Prerequisites

- [Python 3.10+](https://python.org) (or let [uv](https://docs.astral.sh/uv/getting-started/installation/) manage it for you)
- [Deno](https://deno.land) — required by `dspy.ProgramOfThought` for code execution (`winget install DenoLand.Deno` on Windows, `curl -fsSL https://deno.land/install.sh | sh` on macOS/Linux)
- A [GitHub account](https://github.com) (for free access to GitHub Models)
- A `GITHUB_TOKEN` with model access ([get one here](https://github.com/settings/tokens))

## Which file do I need?

| I want to...                                         | Go to                                                                        |
|------------------------------------------------------|------------------------------------------------------------------------------|
| **Understand what DSPy is and why it exists**        | [docs/00-orientation.md](docs/00-orientation.md)                             |
| **Set up my language model**                         | [docs/01-language-models.md](docs/01-language-models.md)                     |
| **Learn how signatures define tasks**                | [docs/02-signatures.md](docs/02-signatures.md)                               |
| **Make my first LM call with DSPy**                  | [docs/03-predict-module.md](docs/03-predict-module.md)                       |
| **Get structured/typed outputs**                     | [docs/04-typed-outputs.md](docs/04-typed-outputs.md)                         |
| **Add reasoning (chain-of-thought)**                 | [docs/05-reasoning-strategies.md](docs/05-reasoning-strategies.md)           |
| **Build multi-step programs**                        | [docs/06-custom-modules.md](docs/06-custom-modules.md)                       |
| **Add retrieval (RAG) or tools**                     | [docs/07-retrieval-and-tools.md](docs/07-retrieval-and-tools.md)             |
| **Prepare training data**                            | [docs/08-data-and-examples.md](docs/08-data-and-examples.md)                |
| **Evaluate my program's quality**                    | [docs/09-evaluation.md](docs/09-evaluation.md)                               |
| **Optimize prompts automatically**                   | [docs/10-optimization.md](docs/10-optimization.md)                           |
| **Save and load optimized programs**                 | [docs/11-saving-loading.md](docs/11-saving-loading.md)                       |
| **Add output validation / assertions**               | [docs/12-assertions-constraints.md](docs/12-assertions-constraints.md)       |
| **Explore caching, async, streaming**                | [docs/13-advanced-patterns.md](docs/13-advanced-patterns.md)                 |
| **Get code NOW for a specific operation**            | [cookbook/](cookbook/) — pick a `.py` file and run it                          |
| **Run a progressive working example**                | [examples/](examples/) — numbered files building to full projects            |

## Learning path

```
00-orientation  (What are LLMs? Raw API call → the problems → enter DSPy)
    │
    ├──→ 01-language-models          ← Configure GitHub Models / Azure OpenAI
    │        │
    │        └──→ 02-signatures      ← Define WHAT the LM should do
    │                 │
    │                 └──→ 03-predict-module    ← Invoke the LM with a signature
    │                          │
    │                 ┌────────┴─────────┐
    │                 │                  │
    │        04-typed-outputs     05-reasoning-strategies
    │                 │                  │
    │                 └────────┬─────────┘
    │                          │
    │                 06-custom-modules  ← Compose modules into programs
    │                          │
    │                 07-retrieval-and-tools  ← RAG and agents
    │                          │
    │                 08-data-and-examples  ← Prepare training data
    │                          │
    │                 09-evaluation     ← Define and measure success
    │                          │
    │                 10-optimization   ← ⭐ THE AHA MOMENT: compile your program
    │                          │
    │                 ┌────────┴────────┐
    │                 │                 │
    │        11-saving-loading   12-assertions-constraints
    │                 │                 │
    │                 └────────┬────────┘
    │                          │
    │                 13-advanced-patterns
    │
    └──→ Cookbook: Quick Recipes     ← Any time, any concept
```

## Repository layout

```
dspy-guide/
├── README.md                              ← You are here
├── pyproject.toml                         ← Project metadata & dependencies (source of truth)
├── requirements.txt                       ← Convenience fallback for pip users
├── .devcontainer/                         ← Codespaces support
│
├── docs/                                  ← LEARNING track (concepts + reference)
│   ├── 00-orientation.md                  What are LLMs, raw API call, the problems, enter DSPy
│   ├── 01-language-models.md              Configuring LMs (GitHub Models + Azure OpenAI)
│   ├── 02-signatures.md                   Inline and class-based signatures, input/output fields
│   ├── 03-predict-module.md               dspy.Predict, Prediction objects, basic invocation
│   ├── 04-typed-outputs.md                Literal, Pydantic, structured data, field constraints
│   ├── 05-reasoning-strategies.md         ChainOfThought, ProgramOfThought, when to use each
│   ├── 06-custom-modules.md               Building dspy.Module subclasses, forward(), composition
│   ├── 07-retrieval-and-tools.md          RAG patterns, tool integration, ReAct
│   ├── 08-data-and-examples.md            dspy.Example, datasets, train/dev splits
│   ├── 09-evaluation.md                   Writing metrics, dspy.Evaluate, interpreting results
│   ├── 10-optimization.md                 BootstrapFewShot, MIPROv2, the compile mental model
│   ├── 11-saving-loading.md               Serialization, program state, deployment
│   ├── 12-assertions-constraints.md       BestOfN, Refine, output validation patterns
│   └── 13-advanced-patterns.md            Caching, streaming, inspect history, multi-model
│
├── cookbook/                               ← DOING track (copy-paste-ready .py files)
│   ├── README.md                          Cookbook index
│   │   # LM Configuration
│   ├── configure-github-models.py         Configure GitHub Models (free, default)
│   ├── configure-azure-openai.py          Configure Azure OpenAI with managed identity
│   ├── configure-local-ollama.py          Configure local Ollama models
│   ├── call-lm-directly.py               Call the LM without modules
│   │   # Signatures
│   ├── signature-inline.py                Inline string signatures
│   ├── signature-class-based.py           Class-based signatures with fields
│   ├── signature-typed-fields.py          Signatures with Literal, list, dict types
│   ├── signature-field-descriptions.py    InputField/OutputField with desc=
│   │   # Core Modules
│   ├── predict-basic.py                   Basic Predict usage
│   ├── chain-of-thought.py               ChainOfThought module
│   ├── program-of-thought.py             ProgramOfThought module
│   ├── react-agent.py                     ReAct module with tools
│   │   # Structured Output
│   ├── output-literal-enum.py             Literal type outputs (classification)
│   ├── output-list.py                     List outputs
│   ├── output-pydantic.py                 Pydantic model outputs
│   ├── output-nested-structures.py        Complex nested structured output
│   │   # Composition
│   ├── module-composition.py              Composing multiple modules
│   ├── multi-stage-pipeline.py            Multi-step pipelines
│   ├── module-with-loop.py                Modules with iteration
│   │   # Data & Evaluation
│   ├── example-objects.py                 Creating dspy.Example objects
│   ├── write-metric.py                    Writing metric functions
│   ├── evaluate-program.py                Running dspy.Evaluate
│   │   # Optimization
│   ├── optimize-bootstrap-fewshot.py      BootstrapFewShot optimizer
│   ├── optimize-random-search.py          BootstrapFewShotWithRandomSearch
│   ├── optimize-mipro.py                  MIPROv2 optimizer
│   ├── save-load-program.py               Save and load optimized programs
│   │   # Validation & Advanced
│   ├── output-validation.py               BestOfN, Refine, manual validation
│   ├── caching.py                         LM call caching patterns
│   ├── streaming.py                       Streaming output
│   └── inspect-history.py                 Inspecting LM call history
│
└── examples/                              ← PROVING track (progressive E2E scenarios)
    ├── 01-hello-dspy.py                   Simplest possible: signature + predict
    ├── 02-sentiment-classifier.py         Classification with typed outputs
    ├── 03-qa-with-reasoning.py            Q&A with ChainOfThought
    ├── 04-entity-extraction.py            Structured extraction from text
    ├── 05-simple-rag.py                   Basic RAG: retrieve + generate
    ├── 06-optimized-classifier.py         Full optimization workflow end-to-end
    ├── 07-multi-hop-qa.py                 Multi-hop reasoning pipeline
    ├── 08-agent-with-tools.py             ReAct agent with custom tools
    ├── OptimizedRAGPipeline/              ← CAPSTONE: Full optimized RAG system
    └── TweetGenerator/                    ← CAPSTONE: Content generation with quality constraints
```

## Cross-reference: DSPy ↔ raw Python + OpenAI SDK

| Task | Raw Python + OpenAI SDK | DSPy |
|------|------------------------|------|
| **Define a task** | Write a prompt string, copy-paste between files | `dspy.Signature("question -> answer")` |
| **Call an LM** | `openai.chat.completions.create(model=..., messages=[...])` | `dspy.Predict(sig)(question="...")` |
| **Switch providers** | Rewrite API calls, change auth, adjust parameters | Change one line: `dspy.LM("azure/gpt-4o")` |
| **Add reasoning** | Manually prepend "Let's think step by step..." | `dspy.ChainOfThought(sig)` |
| **Get structured output** | JSON mode + manual parsing + validation + retries | `answer: list[str] = dspy.OutputField()` |
| **Compose multi-step** | Chain API calls manually, pass outputs as inputs | `dspy.Module` with `forward()` |
| **Add retrieval (RAG)** | Build retriever, format context, stuff into prompt | Module with retriever call in `forward()` |
| **Use tools** | Function calling API + dispatch loop + error handling | `dspy.ReAct(sig, tools=[...])` |
| **Evaluate quality** | Write eval loop, track scores, compute averages | `dspy.Evaluate(devset, metric=fn)` |
| **Optimize prompts** | Trial and error, manually tweak wording | `optimizer.compile(program, trainset=data)` |
| **Few-shot examples** | Hand-pick examples, paste into prompt, hope they help | Automatic via optimizers |
| **Save & redeploy** | Copy prompt strings to config files | `program.save("path")` / `program.load("path")` |
| **Validate outputs** | Write if/else checks, retry on failure | `dspy.BestOfN` / `dspy.Refine` |

## Packages

| Package | Purpose |
|---------|---------|
| `dspy` | Core framework: Signatures, Modules, Optimizers, Evaluation |
| `azure-identity` | *(optional)* Azure OpenAI with managed identity |

## License

This project is licensed under the [MIT License](LICENSE). [DSPy](https://github.com/stanfordnlp/dspy) is developed by Stanford NLP and is also licensed under the MIT License.
