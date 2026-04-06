"""
Multi-stage pipeline.

Build a module that runs several steps in sequence — extract, classify,
and synthesize — wiring outputs from each step into later ones.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python cookbook/multi-stage-pipeline.py

Related doc: docs/06-custom-modules.md
"""

import os
from typing import Literal

import dspy

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)


class ContentAnalysisPipeline(dspy.Module):
    """Analyze content in three stages: extract → classify → synthesize."""

    def __init__(self):
        super().__init__()
        # Stage 1: Extract key entities
        self.extract = dspy.Predict("text -> entities: list[str]")
        # Stage 2: Classify sentiment
        self.classify = dspy.Predict(
            "text -> sentiment: Literal['positive', 'negative', 'neutral']"
        )
        # Stage 3: Synthesize (uses outputs from stages 1 and 2)
        self.synthesize = dspy.ChainOfThought(
            "text, entities, sentiment -> analysis"
        )

    def forward(self, text):
        entities = self.extract(text=text).entities
        sentiment = self.classify(text=text).sentiment
        analysis = self.synthesize(
            text=text,
            entities=entities,
            sentiment=sentiment,
        ).analysis
        return dspy.Prediction(
            entities=entities,
            sentiment=sentiment,
            analysis=analysis,
        )


print("=== Multi-stage content analysis pipeline ===")
pipeline = ContentAnalysisPipeline()

articles = [
    "Apple announced record-breaking Q4 revenue of $94.9 billion, "
    "driven by strong iPhone 16 sales and Services growth. CEO Tim Cook "
    "called it the best quarter in the company's history.",

    "The city of Portland reported a 15% increase in homelessness this year. "
    "Mayor Wheeler acknowledged the crisis but faced criticism from advocates "
    "who say the response has been inadequate.",
]

for article in articles:
    result = pipeline(text=article)
    print(f"\nText:      {article[:70]}...")
    print(f"Entities:  {result.entities}")
    print(f"Sentiment: {result.sentiment}")
    print(f"Analysis:  {result.analysis[:120]}...")
    print("-" * 60)
