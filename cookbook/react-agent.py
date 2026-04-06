"""
ReAct agent with tools.

Build a tool-using agent with dspy.ReAct. The agent reasons about
which tool to call, executes it, observes the result, and repeats.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python cookbook/react-agent.py

Related doc: docs/07-retrieval-and-tools.md
"""

import os
from datetime import date, timedelta

import dspy

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)


# --- Define tools as plain Python functions ---
# DSPy reads the function name, docstring, and type hints automatically.

def calculate(expression: str) -> str:
    """Evaluate a mathematical expression and return the result.
    Examples: '2 + 3', '100 / 7', '2 ** 10'."""
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return str(result)
    except Exception as e:
        return f"Error: {e}"


def get_current_date() -> str:
    """Get today's date in YYYY-MM-DD format."""
    return str(date.today())


def days_between(date1: str, date2: str) -> str:
    """Calculate the number of days between two dates (YYYY-MM-DD format)."""
    try:
        d1 = date.fromisoformat(date1)
        d2 = date.fromisoformat(date2)
        return str(abs((d2 - d1).days))
    except ValueError as e:
        return f"Error: {e}"


# --- Create the agent ---
agent = dspy.ReAct(
    signature="question -> answer",
    tools=[calculate, get_current_date, days_between],
    max_iters=5,
)

# --- Run it ---
print("=== ReAct agent with tools ===")
questions = [
    "What is 2 to the power of 16?",
    "What is today's date, and what day of the week is it?",
    "How many days are there between 2025-01-01 and 2025-12-31?",
]

for question in questions:
    result = agent(question=question)
    print(f"\nQ: {question}")
    print(f"A: {result.answer}")

# --- Show the trajectory of the last call ---
print("\n=== Trajectory (last question) ===")
for key, value in result.trajectory.items():
    print(f"  {key}: {str(value)[:100]}")
