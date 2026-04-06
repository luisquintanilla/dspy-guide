"""
List outputs.

Get structured lists from the LM instead of comma-separated strings.
Works with list[str], list[int], list[dict], and more.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python cookbook/output-list.py

Related doc: docs/04-typed-outputs.md
"""

import os

import dspy

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)

# --- list[str]: keywords ---
print("=== Keywords extraction ===")
extract = dspy.Predict("text -> keywords: list[str]")
result = extract(text="Kubernetes orchestrates containerized applications across clusters, "
                      "handling scaling, load balancing, and self-healing.")
print(f"Keywords: {result.keywords}")
print(f"Count: {len(result.keywords)}")
print(f"Type: {type(result.keywords)}")

# --- list[str]: steps ---
print("\n=== Step-by-step instructions ===")
steps = dspy.Predict("task -> steps: list[str]")
result = steps(task="How to make a cup of pour-over coffee")
for i, step in enumerate(result.steps, 1):
    print(f"  {i}. {step}")

# --- list[dict]: structured records ---
print("\n=== Structured records ===")
extract_people = dspy.Predict("text -> people: list[dict[str, str]]")
result = extract_people(
    text="The team includes Alice (lead engineer, 5 years exp), "
         "Bob (designer, 3 years exp), and Carol (PM, 7 years exp)."
)
for person in result.people:
    print(f"  {person}")
