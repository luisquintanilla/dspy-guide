"""
Pydantic model outputs.

Use Pydantic BaseModel for fully structured, validated, nested outputs.
This is the most powerful way to get structured data from the LM.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python cookbook/output-pydantic.py

Related doc: docs/04-typed-outputs.md
"""

import os

from pydantic import BaseModel, Field

import dspy

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)


# --- Simple Pydantic model ---
class Movie(BaseModel):
    title: str = Field(description="Movie title")
    year: int = Field(description="Release year")
    genre: str = Field(description="Primary genre")
    rating: float = Field(description="Rating out of 10")


class ExtractMovie(dspy.Signature):
    """Extract movie information from the review."""

    review: str = dspy.InputField()
    movie: Movie = dspy.OutputField()


print("=== Simple Pydantic output ===")
extractor = dspy.Predict(ExtractMovie)
result = extractor(review="I finally watched The Shawshank Redemption (1994) last night. "
                          "This drama masterpiece fully deserves its 9.3 rating on IMDb.")
print(f"Title: {result.movie.title}")
print(f"Year: {result.movie.year}")
print(f"Genre: {result.movie.genre}")
print(f"Rating: {result.movie.rating}")
print(f"Type: {type(result.movie)}")


# --- Nested Pydantic models ---
class Address(BaseModel):
    street: str
    city: str
    country: str


class Person(BaseModel):
    name: str = Field(description="Full name")
    age: int = Field(description="Age in years")
    address: Address = Field(description="Home address")


class ExtractPerson(dspy.Signature):
    """Extract person details from the text."""

    text: str = dspy.InputField()
    person: Person = dspy.OutputField()


print("\n=== Nested Pydantic output ===")
extractor = dspy.Predict(ExtractPerson)
result = extractor(text="Maria Garcia, 28, lives at 42 Oak Street in Barcelona, Spain.")
print(f"Name: {result.person.name}")
print(f"Age: {result.person.age}")
print(f"City: {result.person.address.city}")
print(f"Country: {result.person.address.country}")
