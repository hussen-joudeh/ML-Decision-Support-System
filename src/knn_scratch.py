import numpy as np


def vote_share(train, labels, samples, k):
    """Fraction of the k nearest training rows that are positive (label 1)."""
    train = np.asarray(train, dtype=float)
    labels = np.asarray(labels)
    samples = np.atleast_2d(np.asarray(samples, dtype=float))  # one sample -> one row
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= len(train):
        raise ValueError(f"k must be an integer between 1 and {len(train)}, got {k}")
    if samples.shape[1] != train.shape[1]:
        raise ValueError("samples and training rows need the same number of columns")
    shares = []
    for sample in samples:
        # Square root would give the same order.
        distance = np.sum((train - sample) ** 2, axis=1)
        # Stable sort: equal distances keep training order.
        nearest = np.argsort(distance, kind="stable")[:k]
        shares.append(labels[nearest].sum() / k)
    return np.array(shares)


def predict(train, labels, samples, k):
    """Majority vote. A tie (only possible for even k) goes to class 0."""
    return (vote_share(train, labels, samples, k) > 0.5).astype(int)
