"""
TweetGenerator — optimize.py

Optimize the tweet generator to consistently produce high-quality tweets.

Usage:
    export GITHUB_TOKEN="your-token-here"
    uv run python examples/TweetGenerator/optimize.py
"""

import os
import sys

import dspy
from dspy.teleprompt import BootstrapFewShot

sys.path.insert(0, os.path.dirname(__file__))
from generator import TweetGenerator
from metrics import combined_quality

# --- Configure ---
lm = dspy.LM("openai/gpt-4o-mini",
              api_base="https://models.github.ai/inference/v1",
              api_key=os.environ["GITHUB_TOKEN"])
dspy.configure(lm=lm)

# --- Training data (topics + tones) ---
trainset = [
    dspy.Example(
        topic="Python 3.12 performance improvements",
        tone="excited",
        tweet="🚀 Python 3.12 is here and it's FAST! Up to 5% speed boost with the new perf "
              "optimizations. The future of Python is blazing! #Python #Python312 #Programming",
    ),
    dspy.Example(
        topic="benefits of code review",
        tone="informative",
        tweet="Code reviews aren't just about finding bugs — they spread knowledge across "
              "the team and improve code quality over time. Make them a habit. #CodeReview #DevTips",
    ),
    dspy.Example(
        topic="machine learning in healthcare",
        tone="thoughtful",
        tweet="ML in healthcare raises profound questions: Who's responsible when an algorithm "
              "misdiagnoses? How do we ensure equity? The tech is ready — are we? #HealthTech #AI #Ethics",
    ),
    dspy.Example(
        topic="remote work productivity",
        tone="humorous",
        tweet="Working from home: where your commute is 10 seconds but your 'quick break' "
              "is 2 hours on the couch. Still more productive somehow. #RemoteWork #WFH",
    ),
    dspy.Example(
        topic="open source contributions",
        tone="informative",
        tweet="Your first open source PR doesn't have to be code. Fix a typo in docs, "
              "add a test, or improve an error message. Every contribution matters. #OpenSource #DevLife",
    ),
    dspy.Example(
        topic="API design best practices",
        tone="thoughtful",
        tweet="A great API tells you what it does without reading the docs. Name things "
              "clearly, be consistent, and design for the developer who'll use it at 2am. #API #DevTips",
    ),
    dspy.Example(
        topic="climate change technology",
        tone="excited",
        tweet="Solar is now the CHEAPEST electricity source in history! Combined with battery "
              "storage breakthroughs, clean energy is unstoppable. #CleanEnergy #ClimateAction #Solar",
    ),
    dspy.Example(
        topic="learning to code",
        tone="informative",
        tweet="The best programming language to learn first? The one that lets you build "
              "something you care about. Pick a project, then pick the language. #LearnToCode #Programming",
    ),
    dspy.Example(
        topic="cybersecurity basics",
        tone="informative",
        tweet="Use a password manager. Enable 2FA everywhere. Don't click suspicious links. "
              "These three habits block 90% of common attacks. #CyberSecurity #InfoSec",
    ),
    dspy.Example(
        topic="artificial intelligence ethics",
        tone="thoughtful",
        tweet="We don't just need AI that works — we need AI that works fairly. Bias in training "
              "data creates bias in outcomes. Audit your datasets. #AIEthics #ResponsibleAI",
    ),
    dspy.Example(
        topic="containerization with Docker",
        tone="excited",
        tweet="Docker changed how we ship software forever! 'Works on my machine' → 'Works "
              "everywhere.' If you're not containerizing, you're missing out. #Docker #DevOps",
    ),
    dspy.Example(
        topic="mental health for developers",
        tone="thoughtful",
        tweet="Burnout isn't a badge of honor. Take breaks. Set boundaries. Your code will "
              "be better when you're rested. Your health > your sprint velocity. #DevLife #MentalHealth",
    ),
]
trainset = [ex.with_inputs("topic", "tone") for ex in trainset]

# --- Optimize ---
print("Optimizing TweetGenerator...")
generator = TweetGenerator()
optimizer = BootstrapFewShot(
    metric=combined_quality,
    max_bootstrapped_demos=4,
    max_labeled_demos=4,
)
optimized = optimizer.compile(student=generator, trainset=trainset)

# --- Save ---
save_path = os.path.join(os.path.dirname(__file__), "optimized_generator.json")
optimized.save(save_path)
print(f"\nOptimized generator saved to: {save_path}")

# --- Quick demo ---
print("\n=== Quick demo ===")
topics = [
    ("quantum computing breakthroughs", "excited"),
    ("importance of documentation", "informative"),
    ("work-life balance in tech", "humorous"),
]
for topic, tone in topics:
    result = optimized(topic=topic, tone=tone)
    revised = " (revised)" if result.was_revised else ""
    print(f"\n[{tone}] {topic}:")
    print(f"  {result.tweet}{revised}")
    print(f"  Length: {len(result.tweet)} chars | Hashtags: {result.hashtags}")
