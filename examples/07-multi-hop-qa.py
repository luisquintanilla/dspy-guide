"""
07 — Multi-Hop Q&A

Answer complex questions that require connecting information from
multiple documents via iterative retrieval.

Demonstrates: Multi-hop retrieval, query refinement, accumulated context,
dspy.Module with loops.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python examples/07-multi-hop-qa.py

Related docs:
    - docs/06-custom-modules.md
    - docs/07-retrieval-and-tools.md
"""

import os

import dspy

# --- Configure ---
lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)

# --- Knowledge base with facts that must be connected ---
# Answering "Who founded the company that created DSPy?" requires:
#   1. Finding that DSPy was created at Stanford NLP
#   2. Finding that Stanford was founded by Leland Stanford
# These facts are in separate documents — one retrieval pass won't get both.

DOCUMENTS = [
    "DSPy is a framework for programming language models. It replaces prompting "
    "with composable modules and automatic optimization. The project originated "
    "at the Stanford NLP group.",

    "The Stanford NLP group is a research lab within Stanford University's "
    "Department of Computer Science. It is led by Christopher Manning and "
    "has produced influential work in natural language processing.",

    "Stanford University was founded in 1885 by Leland and Jane Stanford "
    "in memory of their son, Leland Stanford Jr. It is located in "
    "Stanford, California.",

    "Omar Khattab is the lead developer of DSPy. He conducted his PhD research "
    "at Stanford NLP, focusing on retrieval-augmented language models and "
    "the ColBERT information retrieval system.",

    "ColBERT is an efficient neural information retrieval model also developed "
    "at Stanford NLP. It uses late interaction for fast and accurate passage "
    "retrieval and was created by Omar Khattab and Matei Zaharia.",

    "Matei Zaharia is a professor at UC Berkeley and co-founder of Databricks. "
    "He created Apache Spark and has collaborated on projects including "
    "ColBERT and DSPy.",

    "Apache Spark is a unified analytics engine for large-scale data processing. "
    "It was originally developed at UC Berkeley's AMPLab.",

    "Christopher Manning is a professor of linguistics and computer science "
    "at Stanford University. He is known for the Stanford NLP toolkit and "
    "the GloVe word embedding method.",
]


# --- Simple keyword retriever ---
def retrieve(query: str, docs: list[str], k: int = 3) -> list[str]:
    query_words = set(query.lower().split())
    scored = []
    for doc in docs:
        doc_words = set(doc.lower().split())
        score = len(query_words & doc_words)
        scored.append((score, doc))
    scored.sort(reverse=True)
    return [doc for _, doc in scored[:k]]


# --- Multi-hop RAG module ---
class MultiHopQA(dspy.Module):
    """Answer questions by retrieving, reasoning, and retrieving again."""

    def __init__(self, docs: list[str], hops: int = 2, k: int = 3):
        super().__init__()
        self.docs = docs
        self.hops = hops
        self.k = k
        self.refine_query = dspy.ChainOfThought(
            "context, question -> next_query"
        )
        self.answer = dspy.ChainOfThought("context, question -> answer")

    def forward(self, question):
        all_passages = []
        queries_used = [question]

        for hop in range(self.hops):
            if hop == 0:
                query = question
            else:
                # Generate a refined query based on what we've found so far
                context = "\n\n".join(all_passages)
                refined = self.refine_query(
                    context=context, question=question
                )
                query = refined.next_query
                queries_used.append(query)

            # Retrieve with the current query
            new_passages = retrieve(query, self.docs, k=self.k)
            for p in new_passages:
                if p not in all_passages:
                    all_passages.append(p)

        # Final answer from all accumulated context
        full_context = "\n\n".join(all_passages)
        result = self.answer(context=full_context, question=question)

        return dspy.Prediction(
            answer=result.answer,
            reasoning=result.reasoning,
            passages_used=len(all_passages),
            queries=queries_used,
        )


# --- Run it ---
qa = MultiHopQA(docs=DOCUMENTS, hops=2, k=3)

# These questions require connecting facts from multiple documents
questions = [
    "Who is the lead developer of DSPy, and where did they do their PhD?",
    "Who founded the university where DSPy was created?",
    "What is the connection between ColBERT and Apache Spark?",
]

print("Multi-Hop Q&A Pipeline")
print("=" * 70)

for question in questions:
    result = qa(question=question)
    print(f"\nQ: {question}")
    print(f"A: {result.answer}")
    print(f"Reasoning: {result.reasoning[:150]}...")
    print(f"Passages used: {result.passages_used}")
    print(f"Queries: {result.queries}")
    print("-" * 70)

print("\nDone! Multi-hop retrieval connects facts that no single document contains.")
