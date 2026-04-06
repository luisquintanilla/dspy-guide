"""
05 — Simple RAG

Build a retrieval-augmented generation pipeline from scratch.
The module retrieves relevant documents, then generates an answer grounded
in the retrieved context.

Demonstrates: dspy.Module composition, retrieval pattern, ChainOfThought
with context.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python examples/05-simple-rag.py

Related docs:
    - docs/06-custom-modules.md
    - docs/07-retrieval-and-tools.md
"""

import os
from typing import Literal

import dspy

# --- Configure ---
lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)

# --- Our "knowledge base" — a small set of documents ---
KNOWLEDGE_BASE = [
    "DSPy is a framework for programming — not prompting — language models. "
    "It was created at Stanford NLP by Omar Khattab and collaborators.",

    "In DSPy, a Signature defines the input/output behavior of an LM call. "
    "Signatures can be inline strings like 'question -> answer' or class-based "
    "with typed fields.",

    "dspy.Predict is the simplest module. It takes a signature and calls the LM. "
    "dspy.ChainOfThought adds a reasoning step before the answer.",

    "DSPy optimizers (like BootstrapFewShot and MIPROv2) automatically improve "
    "prompts by finding the best instructions and few-shot examples. "
    "This is DSPy's biggest differentiator from other frameworks.",

    "Modules in DSPy are Python classes that subclass dspy.Module. They declare "
    "sub-modules in __init__ and wire them together in forward(). "
    "DSPy auto-discovers all sub-modules for optimization.",

    "RAG (Retrieval-Augmented Generation) is a pattern where you retrieve "
    "relevant documents and pass them as context to the LM. "
    "This grounds the LM's response in actual data.",

    "dspy.ReAct creates tool-using agents. You provide Python functions as tools, "
    "and the agent reasons about which tool to call, executes it, "
    "observes the result, and repeats until it has an answer.",

    "The dspy.Evaluate class runs a metric function against a dataset "
    "to measure program quality. Metrics are plain Python functions that "
    "return a score (bool or float).",
]


# --- Simple keyword retriever ---
def retrieve(query: str, docs: list[str], k: int = 3) -> list[str]:
    """Score documents by keyword overlap with the query."""
    query_words = set(query.lower().split())
    scored = []
    for doc in docs:
        doc_words = set(doc.lower().split())
        score = len(query_words & doc_words)
        scored.append((score, doc))
    scored.sort(reverse=True)
    return [doc for _, doc in scored[:k]]


# --- The RAG module ---
class AnswerWithContext(dspy.Signature):
    """Answer the question using only the provided context.
    If the context doesn't contain the answer, say 'I don't have enough information.'"""

    context: str = dspy.InputField(desc="Retrieved passages from the knowledge base")
    question: str = dspy.InputField()
    answer: str = dspy.OutputField(desc="Answer grounded in the context")
    confidence: Literal["high", "medium", "low"] = dspy.OutputField(
        desc="How well the context supports the answer"
    )


class SimpleRAG(dspy.Module):
    """Retrieve relevant documents, then generate a grounded answer."""

    def __init__(self, docs: list[str], k: int = 3):
        super().__init__()
        self.docs = docs
        self.k = k
        self.answer = dspy.ChainOfThought(AnswerWithContext)

    def forward(self, question):
        # Step 1: Retrieve
        passages = retrieve(question, self.docs, k=self.k)
        context = "\n\n".join(passages)

        # Step 2: Generate
        result = self.answer(context=context, question=question)
        return dspy.Prediction(
            answer=result.answer,
            confidence=result.confidence,
            passages=passages,
        )


# --- Run it ---
rag = SimpleRAG(docs=KNOWLEDGE_BASE, k=3)

questions = [
    "What is DSPy?",
    "How do optimizers work in DSPy?",
    "What is ReAct?",
    "What is the capital of Mars?",  # Not in our knowledge base
]

print("Simple RAG Pipeline")
print("=" * 70)

for question in questions:
    result = rag(question=question)
    print(f"\nQ: {question}")
    print(f"A: {result.answer}")
    print(f"Confidence: {result.confidence}")
    print(f"Retrieved {len(result.passages)} passages")
    print("-" * 70)

print("\nDone! The RAG pipeline retrieves relevant docs and grounds its answers.")
print("Notice how 'capital of Mars' gets low confidence — the knowledge base")
print("doesn't have that information.")
