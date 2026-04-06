"""
Streaming output.

Stream LM responses token by token using dspy.streamify().
Useful for interactive UIs and long-form generation.

Note: Cached responses skip streaming and yield only the final Prediction.
This recipe disables caching so streaming is always visible.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python cookbook/streaming.py

Related doc: docs/13-advanced-patterns.md
"""

import asyncio
import os

import dspy
from dspy.streaming import StreamListener, StreamResponse

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"],
              cache=False)  # Disable cache so streaming chunks are visible
dspy.configure(lm=lm)


# --- Basic streaming with a listener ---
async def basic_streaming():
    print("=== Basic streaming (token by token) ===")
    program = dspy.Predict("question -> answer")

    # StreamListener tells dspy.streamify which field to stream
    stream_program = dspy.streamify(
        program,
        stream_listeners=[StreamListener(signature_field_name="answer")],
    )

    output = stream_program(question="Explain how photosynthesis works in 3 sentences.")
    async for chunk in output:
        if isinstance(chunk, StreamResponse):
            print(chunk.chunk, end="", flush=True)
        elif isinstance(chunk, dspy.Prediction):
            print(f"\n\nFinal answer: {chunk.answer[:100]}...")


# --- Streaming with ChainOfThought (stream only the answer, not reasoning) ---
async def field_streaming():
    print("\n\n=== Stream specific fields (answer only) ===")
    program = dspy.ChainOfThought("question -> answer")

    # Only stream the 'answer' field — reasoning is computed but not streamed
    stream_program = dspy.streamify(
        program,
        stream_listeners=[StreamListener(signature_field_name="answer")],
    )

    output = stream_program(question="What are the three laws of thermodynamics?")
    async for chunk in output:
        if isinstance(chunk, StreamResponse):
            print(chunk.chunk, end="", flush=True)
        elif isinstance(chunk, dspy.Prediction):
            print(f"\n\nDone. Full answer length: {len(chunk.answer)} chars")


# --- Run both ---
asyncio.run(basic_streaming())
asyncio.run(field_streaming())
