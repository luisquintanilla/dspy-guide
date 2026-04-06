"""
01 — Hello DSPy

The simplest possible DSPy program: configure a language model,
define a task with a signature, invoke it with Predict, and print the result.

This is the "Hello, World!" of DSPy.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python examples/01-hello-dspy.py

Related docs:
    - docs/00-orientation.md (what is DSPy?)
    - docs/01-language-models.md (configuring LMs)
    - docs/02-signatures.md (how signatures work)
    - docs/03-predict-module.md (how Predict works)
"""

import os

import dspy

# Step 1: Configure the language model
# We use GitHub Models (free). See cookbook/configure-azure-openai.py
# or cookbook/configure-local-ollama.py for alternatives.
lm = dspy.LM(
    "openai/gpt-4o-mini",
    api_base="https://models.github.ai/inference/v1",
    api_key=os.environ["GITHUB_TOKEN"],
)
dspy.configure(lm=lm)

# Step 2: Create a module with an inline signature
# "question -> answer" tells DSPy: take a question, produce an answer.
# No prompt engineering needed — DSPy handles the prompt for you.
qa = dspy.Predict("question -> answer")

# Step 3: Call the module
result = qa(question="What is DSPy?")

# Step 4: Use the result
# The result is a Prediction object with typed fields matching the signature.
print(f"Question: What is DSPy?")
print(f"Answer:   {result.answer}")
print()

# Bonus: Try a few more questions to see it in action
questions = [
    "Who created Python?",
    "What is the tallest mountain on Earth?",
    "Explain recursion in one sentence.",
]

for q in questions:
    result = qa(question=q)
    print(f"Q: {q}")
    print(f"A: {result.answer}")
    print()
