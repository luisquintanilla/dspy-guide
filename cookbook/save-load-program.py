"""
Save and load optimized programs.

After optimization, save the program state so you don't have to
re-optimize. Load it later for inference or further development.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python cookbook/save-load-program.py

Related doc: docs/10-optimization.md
"""

import os
import tempfile

import dspy
from dspy.teleprompt import BootstrapFewShot

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)

# --- Create a simple program and optimize it ---
trainset = [
    dspy.Example(question="Capital of France?", answer="Paris").with_inputs("question"),
    dspy.Example(question="Capital of Japan?", answer="Tokyo").with_inputs("question"),
    dspy.Example(question="Capital of Germany?", answer="Berlin").with_inputs("question"),
    dspy.Example(question="Capital of Italy?", answer="Rome").with_inputs("question"),
    dspy.Example(question="Capital of Spain?", answer="Madrid").with_inputs("question"),
    dspy.Example(question="Capital of Brazil?", answer="Brasilia").with_inputs("question"),
]


def exact_match(example, prediction, trace=None):
    return prediction.answer.strip().lower() == example.answer.strip().lower()


print("=== Optimizing ===")
program = dspy.Predict("question -> answer")
optimizer = BootstrapFewShot(metric=exact_match, max_bootstrapped_demos=3)
optimized = optimizer.compile(student=program, trainset=trainset)

# Test the optimized program
result = optimized(question="Capital of Argentina?")
print(f"Optimized answer: {result.answer}")

# --- Save ---
save_path = os.path.join(tempfile.gettempdir(), "dspy_guide_demo_program.json")
print(f"\n=== Saving to {save_path} ===")
optimized.save(save_path)
print("Saved!")

# --- Load into a fresh program ---
print("\n=== Loading into a fresh program ===")
fresh = dspy.Predict("question -> answer")
fresh.load(save_path)

result = fresh(question="Capital of Australia?")
print(f"Loaded program answer: {result.answer}")

# --- Verify demos were loaded ---
print(f"\n=== Inspecting loaded demos ===")
for name, predictor in fresh.named_predictors():
    demo_count = len(predictor.demos) if hasattr(predictor, "demos") else 0
    print(f"  {name}: {demo_count} demos loaded")

# --- Cleanup ---
os.remove(save_path)
print(f"\nCleaned up {save_path}")
