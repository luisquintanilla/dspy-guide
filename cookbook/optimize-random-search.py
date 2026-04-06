"""
BootstrapFewShotWithRandomSearch optimizer.

Like BootstrapFewShot but tries multiple demo configurations and
picks the best one.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python cookbook/optimize-random-search.py

Related doc: docs/10-optimization.md
"""

import os

import dspy
from dspy.teleprompt import BootstrapFewShotWithRandomSearch

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)

# --- Data ---
trainset = [
    dspy.Example(question="What is 15% of 200?", answer="30").with_inputs("question"),
    dspy.Example(question="What is 2^8?", answer="256").with_inputs("question"),
    dspy.Example(question="If x + 5 = 12, what is x?", answer="7").with_inputs("question"),
    dspy.Example(question="What is 3! (3 factorial)?", answer="6").with_inputs("question"),
    dspy.Example(question="What is the square root of 144?", answer="12").with_inputs("question"),
    dspy.Example(question="What is 25% of 80?", answer="20").with_inputs("question"),
    dspy.Example(question="If 3x = 21, what is x?", answer="7").with_inputs("question"),
    dspy.Example(question="What is 5^3?", answer="125").with_inputs("question"),
    dspy.Example(question="What is 7 * 8?", answer="56").with_inputs("question"),
    dspy.Example(question="What is 100 - 37?", answer="63").with_inputs("question"),
    dspy.Example(question="What is 4! (4 factorial)?", answer="24").with_inputs("question"),
    dspy.Example(question="What is 10% of 350?", answer="35").with_inputs("question"),
    dspy.Example(question="If 2x + 3 = 11, what is x?", answer="4").with_inputs("question"),
    dspy.Example(question="What is the cube root of 27?", answer="3").with_inputs("question"),
    dspy.Example(question="What is 12 * 12?", answer="144").with_inputs("question"),
    dspy.Example(question="What is 50% of 60?", answer="30").with_inputs("question"),
]

devset = [
    dspy.Example(question="What is 20% of 150?", answer="30").with_inputs("question"),
    dspy.Example(question="What is 3^4?", answer="81").with_inputs("question"),
    dspy.Example(question="If x - 8 = 3, what is x?", answer="11").with_inputs("question"),
    dspy.Example(question="What is 6! / 5!?", answer="6").with_inputs("question"),
    dspy.Example(question="What is 9 * 7?", answer="63").with_inputs("question"),
]

# --- Metric ---
def exact_match(example, prediction, trace=None):
    pred = prediction.answer.strip().rstrip(".")
    return pred == example.answer.strip()

# --- Optimize with random search ---
print("=== BootstrapFewShotWithRandomSearch ===")
print("Trying multiple demo configurations...\n")

optimizer = BootstrapFewShotWithRandomSearch(
    metric=exact_match,
    max_bootstrapped_demos=4,
    max_labeled_demos=4,
    num_candidate_programs=6,  # Try 6 different configurations
)

program = dspy.ChainOfThought("question -> answer")
optimized = optimizer.compile(
    student=program,
    trainset=trainset,
)

# --- Evaluate ---
evaluator = dspy.Evaluate(devset=devset, metric=exact_match, num_threads=2)
result = evaluator(optimized)
print(f"\nBest candidate score: {result.score}%")
