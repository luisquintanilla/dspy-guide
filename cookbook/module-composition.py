"""
Module composition.

Build a custom dspy.Module that composes multiple predictors into a
reusable, optimizable pipeline.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python cookbook/module-composition.py

Related doc: docs/06-custom-modules.md
"""

import os

import dspy

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)


# --- Basic: Two predictors in a module ---
class TopicQuestionGenerator(dspy.Module):
    """Extract a topic from text, then generate a question about it."""

    def __init__(self):
        super().__init__()
        self.extract_topic = dspy.Predict("text -> topic")
        self.generate_question = dspy.ChainOfThought("topic -> question")

    def forward(self, text):
        topic = self.extract_topic(text=text).topic
        question = self.generate_question(topic=topic).question
        return dspy.Prediction(topic=topic, question=question)


print("=== Basic module composition ===")
generator = TopicQuestionGenerator()
result = generator(text="Photosynthesis converts sunlight into chemical energy in plants.")
print(f"Topic:    {result.topic}")
print(f"Question: {result.question}")


# --- Nesting: Module inside a module ---
class Summarizer(dspy.Module):
    def __init__(self):
        super().__init__()
        self.summarize = dspy.Predict("text -> summary")

    def forward(self, text):
        return self.summarize(text=text)


class SummarizeAndQuestion(dspy.Module):
    """Compose two modules — Summarizer feeds into a question generator."""

    def __init__(self):
        super().__init__()
        self.summarizer = Summarizer()
        self.questioner = dspy.ChainOfThought("summary -> question")

    def forward(self, text):
        summary = self.summarizer(text=text).summary
        question = self.questioner(summary=summary).question
        return dspy.Prediction(summary=summary, question=question)


print("\n=== Nested module composition ===")
pipeline = SummarizeAndQuestion()
result = pipeline(text="The James Webb Space Telescope orbits the Sun at the L2 Lagrange point, "
                       "about 1.5 million km from Earth, and has captured unprecedented images "
                       "of distant galaxies and exoplanet atmospheres.")
print(f"Summary:  {result.summary}")
print(f"Question: {result.question}")


# --- Inspect: What DSPy discovered ---
print("\n=== Auto-discovered predictors ===")
for name, predictor in pipeline.named_predictors():
    print(f"  {name}")
