"""
Module with iteration (loop).

A module that generates an answer, critiques it, and iteratively
refines it in a loop. Demonstrates conditional logic inside forward().

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python cookbook/module-with-loop.py

Related doc: docs/06-custom-modules.md
"""

import os

import dspy

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)


class IterativeRefiner(dspy.Module):
    """Generate, critique, and refine an answer up to max_iterations times."""

    def __init__(self, max_iterations=3):
        super().__init__()
        self.max_iterations = max_iterations
        self.generate = dspy.ChainOfThought("question -> answer")
        self.critique = dspy.Predict(
            "question, answer -> critique, needs_improvement: bool"
        )
        self.refine = dspy.ChainOfThought(
            "question, answer, critique -> improved_answer"
        )

    def forward(self, question):
        result = self.generate(question=question)
        answer = result.answer
        iterations_used = 0

        for i in range(self.max_iterations):
            feedback = self.critique(question=question, answer=answer)
            if not feedback.needs_improvement:
                break
            refined = self.refine(
                question=question,
                answer=answer,
                critique=feedback.critique,
            )
            answer = refined.improved_answer
            iterations_used = i + 1

        return dspy.Prediction(
            answer=answer,
            iterations_used=iterations_used,
        )


print("=== Iterative refinement ===")
refiner = IterativeRefiner(max_iterations=2)

questions = [
    "Explain quantum entanglement to a 10-year-old.",
    "What are the trade-offs between microservices and monoliths?",
]

for question in questions:
    result = refiner(question=question)
    print(f"\nQ: {question}")
    print(f"A: {result.answer[:200]}...")
    print(f"Iterations used: {result.iterations_used}")
    print("-" * 60)
