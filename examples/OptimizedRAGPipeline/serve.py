"""
OptimizedRAGPipeline — serve.py

Interactive query loop using the optimized RAG pipeline.

Usage:
    export GITHUB_TOKEN="your-token-here"
    uv run python examples/OptimizedRAGPipeline/serve.py
"""

import os
import sys

import dspy

sys.path.insert(0, os.path.dirname(__file__))
from pipeline import RAGPipeline

# --- Configure ---
lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)

# --- Load pipeline ---
pipeline = RAGPipeline(k=5)

optimized_path = os.path.join(os.path.dirname(__file__), "optimized_rag.json")
if os.path.exists(optimized_path):
    pipeline.load(optimized_path)
    print("Loaded optimized pipeline.")
else:
    print("No optimized state found — using baseline pipeline.")
    print("Tip: Run optimize.py first for better results.\n")

# --- Interactive loop ---
print("Python Knowledge Base — Ask a question (or 'quit' to exit)")
print("=" * 60)

while True:
    question = input("\nQ: ").strip()
    if not question or question.lower() in ("quit", "exit", "q"):
        print("Goodbye!")
        break

    result = pipeline(question=question)
    print(f"\nA: {result.answer}")
    print(f"\nReasoning: {result.reasoning[:200]}...")
