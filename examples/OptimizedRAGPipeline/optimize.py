"""
OptimizedRAGPipeline — optimize.py

Optimize the RAG pipeline using BootstrapFewShot and save the result.

Usage:
    export GITHUB_TOKEN="your-token-here"
    uv run python examples/OptimizedRAGPipeline/optimize.py
"""

import os
import sys

import dspy
from dspy.teleprompt import BootstrapFewShot

# Add parent to path for imports
sys.path.insert(0, os.path.dirname(__file__))
from metrics import combined_metric
from pipeline import RAGPipeline

# --- Configure ---
lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)

# --- Training data ---
trainset = [
    dspy.Example(question="Who created Python?", answer="Guido van Rossum"),
    dspy.Example(question="When was Python 3 released?", answer="2008"),
    dspy.Example(question="What is PEP 8?", answer="style guide"),
    dspy.Example(question="What is Python's package manager?", answer="pip"),
    dspy.Example(question="What module creates virtual environments?", answer="venv"),
    dspy.Example(question="What are list comprehensions?", answer="concise way to create lists"),
    dspy.Example(question="What is the GIL?", answer="Global Interpreter Lock"),
    dspy.Example(question="When were type hints introduced?", answer="Python 3.5"),
    dspy.Example(question="What paradigms does Python support?", answer="procedural, object-oriented, functional"),
    dspy.Example(question="What is the Zen of Python?", answer="PEP 20"),
    dspy.Example(question="Name two Python web frameworks", answer="Django and Flask"),
    dspy.Example(question="What is NumPy?", answer="scientific computing"),
    dspy.Example(question="What is duck typing?", answer="types are checked at runtime"),
    dspy.Example(question="When were f-strings introduced?", answer="Python 3.6"),
    dspy.Example(question="What does asyncio provide?", answer="concurrent code"),
    dspy.Example(question="What is the PSF?", answer="Python Software Foundation"),
]
trainset = [ex.with_inputs("question") for ex in trainset]

# --- Optimize ---
print("Optimizing RAG pipeline...")
pipeline = RAGPipeline(k=5)
optimizer = BootstrapFewShot(
    metric=combined_metric,
    max_bootstrapped_demos=4,
    max_labeled_demos=4,
)
optimized = optimizer.compile(student=pipeline, trainset=trainset)

# --- Save ---
save_path = os.path.join(os.path.dirname(__file__), "optimized_rag.json")
optimized.save(save_path)
print(f"\nOptimized pipeline saved to: {save_path}")
print("Run evaluate.py to compare before vs. after.")
