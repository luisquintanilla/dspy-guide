"""
04 — Entity Extraction

Extract structured information from unstructured text using Pydantic models.
Demonstrates: Pydantic outputs, nested types, class-based signatures.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python examples/04-entity-extraction.py

Related docs:
    - docs/02-signatures.md
    - docs/04-typed-outputs.md
"""

import os
from typing import Literal

from pydantic import BaseModel, Field

import dspy

# --- Configure ---
lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)


# --- Define structured output types ---
class Entity(BaseModel):
    name: str = Field(description="The entity's name")
    type: Literal["person", "organization", "location", "product", "date", "other"] = Field(
        description="Entity category"
    )
    context: str = Field(description="Brief context of how the entity appears in the text")


class ExtractionResult(BaseModel):
    entities: list[Entity] = Field(description="All named entities found in the text")
    summary: str = Field(description="One-sentence summary of the text")
    language: str = Field(description="Language of the input text")


class ExtractEntities(dspy.Signature):
    """Extract all named entities and metadata from the given text."""

    text: str = dspy.InputField(desc="Unstructured text to analyze")
    result: ExtractionResult = dspy.OutputField()


# --- Create the extractor ---
extractor = dspy.Predict(ExtractEntities)

# --- Run on sample texts ---
texts = [
    "Apple CEO Tim Cook announced the new iPhone 16 at the Steve Jobs Theater "
    "in Cupertino on September 9, 2024. The device features an A18 chip and "
    "starts at $799.",

    "Researchers at MIT and Stanford published a paper in Nature showing that "
    "CRISPR gene editing can effectively treat sickle cell disease in clinical trials.",

    "The 2024 Paris Olympics saw Simone Biles win gold in the all-around gymnastics "
    "competition, breaking records set at the Tokyo 2020 Games.",
]

print("Entity Extraction Pipeline")
print("=" * 70)

for text in texts:
    result = extractor(text=text)
    extraction = result.result

    print(f"\n{'─' * 70}")
    print(f"Text: {text[:80]}...")
    print(f"Language: {extraction.language}")
    print(f"Summary: {extraction.summary}")
    print(f"Entities ({len(extraction.entities)}):")
    for entity in extraction.entities:
        print(f"  [{entity.type:12}] {entity.name:20} — {entity.context}")

print(f"\n{'─' * 70}")
print("\nEach entity is a validated Pydantic model with guaranteed fields and types.")
