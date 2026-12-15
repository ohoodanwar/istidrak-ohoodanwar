def decide_priority(score: float, threshold: float) -> str:
    """Return 'high' when score reaches or exceeds threshold, otherwise 'normal'."""
    if score >= threshold:
        return "high"
    return "normal"
