"""
Inspect LM call history.

See exactly what prompts were sent and what the LM returned.
Essential for debugging unexpected outputs.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python cookbook/inspect-history.py

Related doc: docs/13-advanced-patterns.md
"""

import os

import dspy

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)

# --- Make some LM calls ---
print("=== Making LM calls ===")
qa = dspy.ChainOfThought("question -> answer")
result1 = qa(question="What is the speed of light?")
result2 = qa(question="Why is the sky blue?")
print(f"Answer 1: {result1.answer[:60]}...")
print(f"Answer 2: {result2.answer[:60]}...")


# --- Inspect the last N calls ---
print("\n=== dspy.inspect_history(n=1) ===")
print("(Shows the full prompt and response for the last call)\n")
dspy.inspect_history(n=1)


# --- Programmatic access to history ---
print("\n=== Programmatic history access ===")
for i, entry in enumerate(lm.history[-2:]):
    print(f"\nCall {i + 1}:")
    print(f"  Model: {entry.get('model', 'N/A')}")
    usage = entry.get("usage", {})
    if usage:
        print(f"  Prompt tokens:     {usage.get('prompt_tokens', 'N/A')}")
        print(f"  Completion tokens: {usage.get('completion_tokens', 'N/A')}")
    output = entry.get("outputs", ["N/A"])[0]
    print(f"  Output preview: {str(output)[:80]}...")


# --- Per-module history ---
print("\n=== Per-module history ===")


class MyPipeline(dspy.Module):
    def __init__(self):
        super().__init__()
        self.step1 = dspy.Predict("text -> topic")
        self.step2 = dspy.Predict("topic -> question")

    def forward(self, text):
        topic = self.step1(text=text).topic
        question = self.step2(topic=topic).question
        return dspy.Prediction(topic=topic, question=question)


pipeline = MyPipeline()
result = pipeline(text="Black holes are regions of spacetime where gravity is so strong "
                       "that nothing can escape.")
print(f"Topic:    {result.topic}")
print(f"Question: {result.question}")

print("\nPipeline's LM history (last 2 calls):")
pipeline.inspect_history(n=2)
