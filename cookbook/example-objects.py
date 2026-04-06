"""
Example objects.

Create dspy.Example objects, mark inputs vs labels, build datasets,
and split into train/dev sets.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python cookbook/example-objects.py

Related doc: docs/08-data-and-examples.md
"""

import random

import dspy

# --- Create an Example ---
print("=== Creating Examples ===")
example = dspy.Example(
    question="What is the capital of France?",
    answer="Paris",
)

print(f"Fields: {list(example.keys())}")
print(f"question: {example.question}")
print(f"answer:   {example.answer}")

# --- Mark inputs ---
print("\n=== Marking inputs with .with_inputs() ===")
example = example.with_inputs("question")
print(f"Inputs: {example.inputs()}")
print(f"Labels: {example.labels()}")

# --- Multiple inputs ---
print("\n=== Multiple inputs ===")
rag_example = dspy.Example(
    context="France is a country in Europe. Its capital is Paris.",
    question="What is the capital of France?",
    answer="Paris",
).with_inputs("context", "question")

print(f"Input fields:  {list(rag_example.inputs().keys())}")
print(f"Label fields:  {list(rag_example.labels().keys())}")

# --- Build a dataset ---
print("\n=== Building a dataset ===")
dataset = [
    dspy.Example(question="What is 2+2?", answer="4").with_inputs("question"),
    dspy.Example(question="What is 3*5?", answer="15").with_inputs("question"),
    dspy.Example(question="What is 10/2?", answer="5").with_inputs("question"),
    dspy.Example(question="What is 7-3?", answer="4").with_inputs("question"),
    dspy.Example(question="What is 2^3?", answer="8").with_inputs("question"),
    dspy.Example(question="What is 9+1?", answer="10").with_inputs("question"),
]
print(f"Dataset size: {len(dataset)}")

# --- From a list of dicts ---
print("\n=== From raw dicts ===")
raw_data = [
    {"question": "Capital of Japan?", "answer": "Tokyo"},
    {"question": "Capital of Germany?", "answer": "Berlin"},
]
from_dicts = [dspy.Example(**row).with_inputs("question") for row in raw_data]
print(f"Created {len(from_dicts)} examples from dicts")

# --- Train/dev split ---
print("\n=== Train/dev split ===")
random.seed(42)
random.shuffle(dataset)
split = int(0.7 * len(dataset))
trainset = dataset[:split]
devset = dataset[split:]
print(f"Train: {len(trainset)}, Dev: {len(devset)}")

# --- Useful methods ---
print("\n=== Useful methods ===")
ex = dataset[0]
print(f"toDict():  {ex.toDict()}")
print(f"copy():    {ex.copy(answer='CHANGED').answer}")
print(f"without(): {list(ex.without('answer').keys())}")
