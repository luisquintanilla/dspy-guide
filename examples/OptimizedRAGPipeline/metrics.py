"""
OptimizedRAGPipeline — metrics.py

Quality metrics for evaluating the RAG pipeline.
"""


def answer_correctness(example, prediction, trace=None):
    """Check if the expected answer appears in the prediction."""
    if not prediction.answer:
        return False
    return example.answer.lower() in prediction.answer.lower()


def answer_groundedness(example, prediction, trace=None):
    """Check if the answer is grounded in the retrieved context."""
    if not prediction.answer or not prediction.context:
        return False
    # Simple check: key words from the answer appear in the context
    answer_words = set(prediction.answer.lower().split())
    context_words = set(prediction.context.lower().split())
    overlap = len(answer_words & context_words) / max(len(answer_words), 1)
    return overlap >= 0.3


def combined_metric(example, prediction, trace=None):
    """Combined metric: must be both correct and grounded."""
    correct = answer_correctness(example, prediction, trace)
    grounded = answer_groundedness(example, prediction, trace)
    return correct and grounded
