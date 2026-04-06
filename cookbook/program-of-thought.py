"""
ProgramOfThought module.

Makes the LM write and execute code to solve the problem,
rather than reasoning in natural language.

Requires: Deno runtime (https://deno.land) for code execution.
    Install: winget install DenoLand.Deno   (Windows)
             curl -fsSL https://deno.land/install.sh | sh   (macOS/Linux)

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python cookbook/program-of-thought.py

Related doc: docs/05-reasoning-strategies.md
"""

import os

import dspy

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)

# --- Basic ProgramOfThought ---
print("=== Precise calculation ===")
pot = dspy.ProgramOfThought("question -> answer: float")
result = pot(question="What is the sum of all even numbers from 1 to 100?")
print(f"Answer: {result.answer}")
print("(Correct answer: 2550)")

# --- Complex math ---
print("\n=== Complex math ===")
pot_math = dspy.ProgramOfThought("question -> answer: float")
result = pot_math(question="A ball is dropped from a height of 10 meters. "
                           "Each bounce reaches 60% of the previous height. "
                           "What is the total distance traveled after 5 bounces?")
print(f"Answer: {result.answer} meters")

# --- Comparing strategies ---
print("\n=== Strategy comparison ===")
question = "What is 17 factorial?"

cot = dspy.ChainOfThought("question -> answer: int")
pot = dspy.ProgramOfThought("question -> answer: int")

print(f"ChainOfThought: {cot(question=question).answer}")
print(f"ProgramOfThought: {pot(question=question).answer}")
print("(Correct answer: 355,687,428,096,000)")
