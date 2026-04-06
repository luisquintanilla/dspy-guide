"""
TweetGenerator — generator.py

A DSPy module that generates engaging tweets about a given topic,
with proper formatting, hashtags, and length constraints.
"""

from typing import Literal

import dspy


class GenerateTweet(dspy.Signature):
    """Generate an engaging, informative tweet about the given topic.
    The tweet must be concise (under 280 characters), include relevant hashtags,
    and be written in the specified tone."""

    topic: str = dspy.InputField(desc="The topic to tweet about")
    tone: Literal["informative", "excited", "thoughtful", "humorous"] = dspy.InputField(
        desc="The desired tone of the tweet"
    )
    tweet: str = dspy.OutputField(
        desc="The tweet text, under 280 characters, with 1-3 hashtags"
    )
    hashtags: list[str] = dspy.OutputField(
        desc="The hashtags used in the tweet, without the # symbol"
    )


class TweetGenerator(dspy.Module):
    """Generate a tweet, then self-critique and refine it."""

    def __init__(self):
        super().__init__()
        self.draft = dspy.ChainOfThought(GenerateTweet)
        self.critique = dspy.Predict(
            "tweet, topic -> critique, needs_revision: bool"
        )
        self.revise = dspy.ChainOfThought(
            "tweet, topic, tone, critique -> revised_tweet: str, hashtags: list[str]"
        )

    def forward(self, topic, tone="informative"):
        # Step 1: Generate draft
        draft = self.draft(topic=topic, tone=tone)
        tweet = draft.tweet
        hashtags = draft.hashtags

        # Step 2: Self-critique
        feedback = self.critique(tweet=tweet, topic=topic)

        # Step 3: Revise if needed
        if feedback.needs_revision:
            revision = self.revise(
                tweet=tweet,
                topic=topic,
                tone=tone,
                critique=feedback.critique,
            )
            tweet = revision.revised_tweet
            hashtags = revision.hashtags

        return dspy.Prediction(
            tweet=tweet,
            hashtags=hashtags,
            was_revised=feedback.needs_revision,
        )
