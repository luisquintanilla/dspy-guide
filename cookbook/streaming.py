"""
Streaming output.

Stream LM responses token by token using dspy.streamify().
Useful for interactive UIs and long-form generation.

Setup:
    export GITHUB_TOKEN="your-token-here"
    uv run python cookbook/streaming.py

Related doc: docs/13-advanced-patterns.md
"""

import asyncio
import os

import dspy

lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)


# --- Basic streaming ---
async def basic_streaming():
    print("=== Basic streaming ===")
    program = dspy.Predict("question -> answer")
    stream_program = dspy.streamify(program)

    output = stream_program(question="Explain how photosynthesis works in 3 sentences.")
    async for chunk in output:
        if isinstance(chunk, dspy.Prediction):
            print(f"\n\nFinal answer: {chunk.answer[:100]}...")
        else:
            print(chunk, end="", flush=True)


# --- Streaming with specific field listeners ---
async def field_streaming():
    print("\n\n=== Stream specific fields ===")
    from dspy.streaming import StreamListener

    program = dspy.ChainOfThought("question -> answer")
    listeners = [StreamListener(signature_field_name="answer")]
    stream_program = dspy.streamify(program, stream_listeners=listeners)

    output = stream_program(question="What are the three laws of thermodynamics?")
    async for chunk in output:
        if isinstance(chunk, dspy.Prediction):
            print(f"\n\nDone. Full answer length: {len(chunk.answer)} chars")
        else:
            print(chunk, end="", flush=True)


# --- Run both ---
asyncio.run(basic_streaming())
asyncio.run(field_streaming())
