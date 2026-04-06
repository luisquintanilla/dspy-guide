"""
TweetGenerator — metrics.py

Quality metrics for evaluating generated tweets.
"""


def length_ok(example, prediction, trace=None):
    """Tweet must be under 280 characters."""
    return len(prediction.tweet) <= 280


def has_hashtags(example, prediction, trace=None):
    """Tweet must contain at least one hashtag."""
    return "#" in prediction.tweet or (
        hasattr(prediction, "hashtags") and len(prediction.hashtags) > 0
    )


def topic_relevant(example, prediction, trace=None):
    """At least one word from the topic appears in the tweet."""
    topic_words = set(example.topic.lower().split())
    tweet_words = set(prediction.tweet.lower().split())
    # Remove very short words (articles, etc.)
    topic_words = {w for w in topic_words if len(w) > 3}
    return len(topic_words & tweet_words) > 0


def not_too_short(example, prediction, trace=None):
    """Tweet should have at least 30 characters of substance."""
    return len(prediction.tweet) >= 30


def combined_quality(example, prediction, trace=None):
    """All quality checks must pass."""
    checks = [
        length_ok(example, prediction, trace),
        has_hashtags(example, prediction, trace),
        topic_relevant(example, prediction, trace),
        not_too_short(example, prediction, trace),
    ]
    return all(checks)
