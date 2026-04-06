"""
OptimizedRAGPipeline — pipeline.py

The DSPy program: a multi-step RAG pipeline that retrieves relevant
documents, then generates a grounded answer with reasoning.
"""

import dspy


# --- Knowledge base (in a real app, this would be a vector DB) ---
KNOWLEDGE_BASE = [
    "Python was created by Guido van Rossum and first released in 1991. "
    "It emphasizes code readability with significant use of whitespace.",

    "Python 3.0 was released in 2008. It was a major revision that was not "
    "completely backward-compatible with Python 2.",

    "PEP 8 is the style guide for Python code. It recommends using 4 spaces "
    "per indentation level and limiting lines to 79 characters.",

    "Python's package manager is pip. The Python Package Index (PyPI) hosts "
    "over 400,000 packages as of 2024.",

    "Virtual environments in Python isolate project dependencies. The venv "
    "module is included in the standard library since Python 3.3.",

    "List comprehensions in Python provide a concise way to create lists. "
    "They are generally faster than equivalent for loops.",

    "Python's Global Interpreter Lock (GIL) allows only one thread to execute "
    "Python bytecode at a time, which can limit multi-threaded performance.",

    "Type hints were introduced in Python 3.5 via PEP 484. They are optional "
    "and do not affect runtime behavior but help with code documentation and IDE support.",

    "Python supports multiple programming paradigms: procedural, object-oriented, "
    "and functional programming.",

    "The Zen of Python (PEP 20) contains 19 aphorisms including 'Explicit is "
    "better than implicit' and 'Simple is better than complex'.",

    "Django and Flask are popular Python web frameworks. Django follows the "
    "'batteries included' philosophy while Flask is a lightweight microframework.",

    "NumPy is the fundamental package for scientific computing in Python. "
    "It provides support for large multi-dimensional arrays and matrices.",

    "Python uses duck typing: 'If it walks like a duck and quacks like a duck, "
    "it must be a duck.' Types are checked at runtime, not compile time.",

    "f-strings (formatted string literals) were introduced in Python 3.6. "
    "They provide a way to embed expressions inside string literals using curly braces.",

    "Python's asyncio module provides infrastructure for writing concurrent "
    "code using the async/await syntax, introduced in Python 3.5.",

    "The Python Software Foundation (PSF) is a non-profit organization that "
    "holds the intellectual property rights for the Python language.",
]


def retrieve(query: str, docs: list[str] | None = None, k: int = 3) -> list[str]:
    """Simple keyword retriever (replace with vector search in production)."""
    corpus = docs or KNOWLEDGE_BASE
    query_words = set(query.lower().split())
    scored = []
    for doc in corpus:
        doc_words = set(doc.lower().split())
        score = len(query_words & doc_words)
        scored.append((score, doc))
    scored.sort(reverse=True)
    return [doc for _, doc in scored[:k]]


# --- Signatures ---
class AssessRelevance(dspy.Signature):
    """Assess whether the passage is relevant to the question."""

    question: str = dspy.InputField()
    passage: str = dspy.InputField()
    relevance: float = dspy.OutputField(desc="Relevance score from 0.0 to 1.0")


class AnswerQuestion(dspy.Signature):
    """Answer the question based on the provided context.
    If the context doesn't contain the answer, say 'I don't know based on the given context.'"""

    context: str = dspy.InputField(desc="Relevant passages from the knowledge base")
    question: str = dspy.InputField()
    answer: str = dspy.OutputField(desc="Concise, factual answer grounded in the context")


# --- The pipeline ---
class RAGPipeline(dspy.Module):
    """Retrieve → Rerank → Answer."""

    def __init__(self, k: int = 5):
        super().__init__()
        self.k = k
        self.rerank = dspy.Predict(AssessRelevance)
        self.answer = dspy.ChainOfThought(AnswerQuestion)

    def forward(self, question):
        # Step 1: Retrieve candidate passages
        candidates = retrieve(question, k=self.k)

        # Step 2: Rerank by relevance
        scored = []
        for passage in candidates:
            result = self.rerank(question=question, passage=passage)
            scored.append((result.relevance, passage))
        scored.sort(reverse=True)
        top_passages = [p for _, p in scored[:3]]

        # Step 3: Generate answer from top passages
        context = "\n\n".join(top_passages)
        result = self.answer(context=context, question=question)

        return dspy.Prediction(
            answer=result.answer,
            reasoning=result.reasoning,
            context=context,
        )
