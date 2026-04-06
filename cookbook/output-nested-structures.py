"""
Complex nested structured output.

Combine Pydantic models, lists, and Literal types for rich structured data.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python cookbook/output-nested-structures.py

Related doc: docs/04-typed-outputs.md
"""

import os
from typing import Literal

from pydantic import BaseModel, Field

import dspy

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)


# --- Complex nested structure ---
class Ingredient(BaseModel):
    name: str
    quantity: str = Field(description="Amount with unit, e.g. '2 cups'")
    is_optional: bool = Field(default=False)


class Recipe(BaseModel):
    name: str
    servings: int
    prep_time_minutes: int
    difficulty: Literal["easy", "medium", "hard"]
    ingredients: list[Ingredient]
    steps: list[str]


class ExtractRecipe(dspy.Signature):
    """Extract a complete recipe from the given text."""

    text: str = dspy.InputField(desc="Text describing a recipe")
    recipe: Recipe = dspy.OutputField()


print("=== Complex nested extraction ===")
extractor = dspy.Predict(ExtractRecipe)
result = extractor(
    text="Classic Guacamole (serves 4, takes about 10 minutes, very easy): "
         "Mash 3 ripe avocados in a bowl. Mix in half a diced onion, "
         "2 diced tomatoes, a minced jalapeño, juice of 2 limes, "
         "and a handful of chopped cilantro. Season with salt. "
         "Optionally add a clove of minced garlic. "
         "Step 1: Cut avocados and scoop into bowl. "
         "Step 2: Mash to desired consistency. "
         "Step 3: Fold in remaining ingredients. "
         "Step 4: Season and serve immediately."
)

recipe = result.recipe
print(f"Name: {recipe.name}")
print(f"Servings: {recipe.servings}")
print(f"Prep time: {recipe.prep_time_minutes} min")
print(f"Difficulty: {recipe.difficulty}")
print(f"\nIngredients ({len(recipe.ingredients)}):")
for ing in recipe.ingredients:
    optional = " (optional)" if ing.is_optional else ""
    print(f"  - {ing.quantity} {ing.name}{optional}")
print(f"\nSteps ({len(recipe.steps)}):")
for i, step in enumerate(recipe.steps, 1):
    print(f"  {i}. {step}")
