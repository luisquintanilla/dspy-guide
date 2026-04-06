# Retrieval and Tools

> **What you'll learn:** How to build RAG (retrieval-augmented generation) pipelines and tool-using agents with `dspy.Module` and `dspy.ReAct`.

**Prerequisites:** [06-custom-modules.md](06-custom-modules.md)

---

## Why retrieval?

Language models know a lot, but they don't know **your** data. If you ask about a private document, yesterday's meeting notes, or a specific product catalog — the LM will either hallucinate or refuse.

**RAG (retrieval-augmented generation)** fixes this by:

1. **Retrieving** relevant documents from your data store
2. **Passing** those documents to the LM as context
3. **Generating** an answer grounded in real information

In DSPy, RAG is just a module that calls a retriever inside `forward()`.

---

## The simplest RAG pattern

A RAG pipeline is a `dspy.Module` with two steps:

```python
import dspy

class SimpleRAG(dspy.Module):
    def __init__(self, docs):
        super().__init__()
        self.docs = docs
        self.answer = dspy.ChainOfThought("context, question -> answer")

    def forward(self, question):
        # Step 1: Retrieve (simple keyword search here)
        context = self.retrieve(question)
        # Step 2: Generate answer from context
        return self.answer(context=context, question=question)

    def retrieve(self, query, k=3):
        """Simple retrieval: score docs by keyword overlap."""
        query_words = set(query.lower().split())
        scored = []
        for doc in self.docs:
            doc_words = set(doc.lower().split())
            score = len(query_words & doc_words)
            scored.append((score, doc))
        scored.sort(reverse=True)
        return "\n\n".join(doc for _, doc in scored[:k])
```

**Key insight:** The retriever is just Python — a function, a database call, an API request, whatever you want. DSPy doesn't force you into a specific retriever. Your `forward()` method wires retrieval and generation together.

---

## Using DSPy's built-in retrievers

DSPy provides `dspy.retrievers.Embeddings` for embedding-based retrieval with automatic FAISS indexing:

```python
from dspy.retrievers import Embeddings

# Create an embedding-based retriever
retriever = Embeddings(
    corpus=["Document 1...", "Document 2...", "Document 3..."],
    embedder=your_embedding_function,  # function: str -> numpy array
    k=5,
)

# Query it
result = retriever(query="search terms")
print(result.passages)  # List of matching documents
```

For many use cases, though, a simple custom retriever (keyword overlap, TF-IDF, or a call to your vector database) is perfectly fine and easier to understand.

---

## RAG with a class-based signature

For production RAG, use a class-based signature with descriptive fields:

```python
class AnswerFromContext(dspy.Signature):
    """Answer the question based only on the provided context.
    If the context doesn't contain the answer, say so."""

    context: str = dspy.InputField(desc="Retrieved passages from the knowledge base")
    question: str = dspy.InputField()
    answer: str = dspy.OutputField(desc="Answer grounded in the context")
    confidence: Literal["high", "medium", "low"] = dspy.OutputField(
        desc="How well the context supports the answer"
    )
```

The docstring becomes the instruction, and `desc=` guides the LM on what each field means. This produces better-grounded answers than a bare inline signature.

---

## Multi-hop retrieval

Sometimes one retrieval pass isn't enough. The answer might require connecting information from multiple documents. Multi-hop retrieval solves this:

```python
class MultiHopRAG(dspy.Module):
    """Retrieve, reason, retrieve again, then answer."""

    def __init__(self, docs, hops=2):
        super().__init__()
        self.docs = docs
        self.hops = hops
        self.generate_query = dspy.ChainOfThought(
            "context, question -> next_query"
        )
        self.answer = dspy.ChainOfThought("context, question -> answer")

    def forward(self, question):
        context = ""
        for hop in range(self.hops):
            if hop == 0:
                query = question
            else:
                query = self.generate_query(
                    context=context, question=question
                ).next_query

            new_passages = self.retrieve(query)
            context = context + "\n\n" + new_passages

        return self.answer(context=context, question=question)

    def retrieve(self, query, k=3):
        query_words = set(query.lower().split())
        scored = [(len(query_words & set(d.lower().split())), d) for d in self.docs]
        scored.sort(reverse=True)
        return "\n\n".join(d for _, d in scored[:k])
```

**How it works:**

1. **Hop 1:** Retrieve documents matching the original question.
2. **Intermediate reasoning:** The LM generates a follow-up query based on what it found.
3. **Hop 2:** Retrieve more documents using the follow-up query.
4. **Final answer:** Generate from all accumulated context.

This is powerful for questions like "Who mentored the person who invented X?" — where you first need to find who invented X, then find information about that person's mentor.

---

## Tools and agents with ReAct

Sometimes retrieval isn't enough. You need the LM to **take actions** — search the web, call an API, run a calculation. DSPy provides `dspy.ReAct` for this.

### What is ReAct?

ReAct (Reasoning + Acting) is a pattern where the LM:

1. **Thinks** about what to do next
2. **Picks a tool** and calls it
3. **Observes** the result
4. **Repeats** until it has enough information to answer

### Defining tools

Tools are regular Python functions. DSPy reads their names, docstrings, and type hints automatically:

```python
def search_knowledge_base(query: str) -> str:
    """Search the internal knowledge base for relevant information."""
    # Your search logic here
    return "Found: ..."

def calculate(expression: str) -> str:
    """Evaluate a mathematical expression and return the result."""
    return str(eval(expression))

def get_current_date() -> str:
    """Get today's date."""
    from datetime import date
    return str(date.today())
```

**What DSPy extracts from each function:**
- **Name:** The function name (`search_knowledge_base`)
- **Description:** The docstring
- **Arguments:** From type hints (`query: str`)

### Creating a ReAct agent

```python
agent = dspy.ReAct(
    signature="question -> answer",
    tools=[search_knowledge_base, calculate, get_current_date],
    max_iters=5,
)

result = agent(question="How many days until the end of this year?")
print(result.answer)
```

### The agent loop

Internally, ReAct runs a loop:

```
Iteration 1:
  Thought: "I need to know today's date first."
  Tool:    get_current_date()
  Result:  "2025-04-06"

Iteration 2:
  Thought: "Now I need to calculate days remaining."
  Tool:    calculate("(date(2025,12,31) - date(2025,4,6)).days")
  Result:  "269"

Iteration 3:
  Thought: "I have the answer."
  Tool:    finish()
  Answer:  "There are 269 days until the end of 2025."
```

The loop stops when:
- The agent calls the special `finish` tool (added automatically)
- `max_iters` is reached (default: 20)

### Accessing the trajectory

```python
result = agent(question="...")
# The full thought/action/observation trace
for key, value in result.trajectory.items():
    print(f"  {key}: {value}")
```

---

## When to use what

| Pattern | Use when... | Example |
|---------|-------------|---------|
| **Simple RAG** | You have documents and want to answer questions about them | FAQ bot, document Q&A |
| **Multi-hop RAG** | The answer requires connecting multiple documents | Research questions, complex fact-finding |
| **ReAct agent** | You need the LM to take actions (search, calculate, call APIs) | Assistant with tools, automated workflows |
| **Plain module** | No external data needed — LM knowledge is enough | Translation, classification, summarization |

---

## Common mistakes

| Mistake | Fix |
|---------|-----|
| Stuffing too much context into the prompt | Retrieve fewer, more relevant documents (lower `k`) |
| Not telling the LM to stay grounded | Add instructions like "Answer based only on the context" |
| Giving the agent too many tools | Start with 2–3 tools; more tools = more confusion |
| Setting `max_iters` too high | Start with 5; most tasks finish in 2–3 iterations |

---

## What's next

| Next step | Where |
|-----------|-------|
| Prepare training data | [08-data-and-examples.md](08-data-and-examples.md) |
| Try a simple RAG pipeline | [examples/05-simple-rag.py](../examples/05-simple-rag.py) |
| Build a multi-hop QA system | [examples/07-multi-hop-qa.py](../examples/07-multi-hop-qa.py) |
| Create a ReAct agent | [cookbook/react-agent.py](../cookbook/react-agent.py) |
| See a full agent example | [examples/08-agent-with-tools.py](../examples/08-agent-with-tools.py) |
