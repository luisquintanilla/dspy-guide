"""
08 — Agent with Tools

Build a ReAct agent that can reason about problems and call tools
to gather information and perform calculations.

Demonstrates: dspy.ReAct, tool definition, agent trajectory,
multi-step reasoning.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python examples/08-agent-with-tools.py

Related docs:
    - docs/06-custom-modules.md
    - docs/07-retrieval-and-tools.md
"""

import os
from datetime import date

import dspy

# --- Configure ---
lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)


# --- Define tools ---
# Tools are plain Python functions. DSPy extracts the name, docstring,
# and argument types automatically.

PRODUCT_CATALOG = {
    "laptop": {"name": "ProBook Laptop", "price": 999.99, "stock": 15},
    "keyboard": {"name": "MechKey Pro", "price": 149.99, "stock": 42},
    "monitor": {"name": "UltraView 27\"", "price": 449.99, "stock": 8},
    "mouse": {"name": "ErgoGlide Mouse", "price": 79.99, "stock": 63},
    "headphones": {"name": "SoundWave Pro", "price": 199.99, "stock": 22},
}


def lookup_product(product_name: str) -> str:
    """Look up a product in the catalog by name. Returns price, stock, and full name.
    Available products: laptop, keyboard, monitor, mouse, headphones."""
    key = product_name.lower().strip()
    if key in PRODUCT_CATALOG:
        p = PRODUCT_CATALOG[key]
        return f"{p['name']}: ${p['price']:.2f}, {p['stock']} in stock"
    return f"Product '{product_name}' not found. Available: {', '.join(PRODUCT_CATALOG.keys())}"


def calculate(expression: str) -> str:
    """Evaluate a mathematical expression. Examples: '999.99 * 2', '449.99 + 149.99',
    '100 - 79.99'. Use Python math syntax."""
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return str(round(result, 2))
    except Exception as e:
        return f"Error: {e}"


def get_current_date() -> str:
    """Get today's date in YYYY-MM-DD format."""
    return str(date.today())


def check_budget(amount: str, budget: str) -> str:
    """Check if an amount is within budget. Returns whether the purchase is affordable."""
    try:
        amt = float(amount)
        bgt = float(budget)
        if amt <= bgt:
            return f"${amt:.2f} is within budget of ${bgt:.2f}. You have ${bgt - amt:.2f} remaining."
        else:
            return f"${amt:.2f} exceeds budget of ${bgt:.2f} by ${amt - bgt:.2f}."
    except ValueError:
        return "Error: Please provide numeric values for amount and budget."


# --- Create the agent ---
agent = dspy.ReAct(
    signature="question -> answer",
    tools=[lookup_product, calculate, get_current_date, check_budget],
    max_iters=8,
)

# --- Run scenarios ---
scenarios = [
    "What is the total cost of buying a laptop and a monitor?",
    "I have a budget of $500. Can I buy a keyboard and a pair of headphones? "
    "If so, how much will I have left over?",
    "Which is the cheapest product available, and how many are in stock?",
]

print("Product Catalog Agent")
print("=" * 70)

for question in scenarios:
    result = agent(question=question)
    print(f"\nQ: {question}")
    print(f"A: {result.answer}")

    # Show the agent's reasoning trajectory
    thoughts = [v for k, v in result.trajectory.items() if k.startswith("thought_")]
    tools_used = [v for k, v in result.trajectory.items() if k.startswith("tool_name_")]
    print(f"Steps: {len(thoughts)} thoughts, tools used: {tools_used}")
    print("-" * 70)

print("\nDone! The agent reasons about which tools to call and chains results together.")
