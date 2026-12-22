"""Checks for the NumPy KNN. Run from the project folder: python tests/test_knn.py"""
import sys
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

sys.path.insert(0, "src")
import knn_scratch

X = np.array([[0.], [1.], [2.], [3.]])
y = np.array([1, 0, 1, 0])

# Hand-checkable votes: query 0.4 has neighbours 0, 1, 2 in that order.
assert knn_scratch.vote_share(X, y, [[0.4]], 1)[0] == 1.0
assert knn_scratch.vote_share(X, y, [[0.4]], 2)[0] == 0.5
assert abs(knn_scratch.vote_share(X, y, [[0.4]], 3)[0] - 2 / 3) < 1e-12

# A tied vote (even k) goes to class 0, as in scikit-learn.
assert knn_scratch.predict(X, y, [[0.5]], 2)[0] == 0

# Equal distances keep training order: -1 and 1 are both 1 away from 0.
assert knn_scratch.predict([[-1.], [1.]], [1, 0], [[0.]], 1)[0] == 1
assert knn_scratch.predict([[1.], [-1.]], [0, 1], [[0.]], 1)[0] == 0

# One sample as a flat list, and several samples at once.
assert knn_scratch.predict(X, y, [0.4], 1).tolist() == [1]
assert knn_scratch.predict(X, y, [[0.4], [2.6]], 1).tolist() == [1, 0]

# Invalid k and mismatched columns raise clear errors.
for bad in [0, -1, 5, 2.5]:
    try:
        knn_scratch.predict(X, y, [[0.]], bad)
        raise AssertionError(f"k={bad} was accepted")
    except ValueError:
        pass
try:
    knn_scratch.predict(X, y, [[0., 1.]], 1)
    raise AssertionError("wrong column count was accepted")
except ValueError:
    pass

# Same answers and vote shares as scikit-learn on random data.
rng = np.random.default_rng(0)
A, B = rng.normal(size=(300, 5)), rng.normal(size=(100, 5))
labels = (A[:, 0] + rng.normal(size=300) > 0).astype(int)
for k in [1, 4, 7, 25]:
    ref = KNeighborsClassifier(k).fit(A, labels)
    assert (knn_scratch.predict(A, labels, B, k) == ref.predict(B)).all()
    assert np.allclose(knn_scratch.vote_share(A, labels, B, k), ref.predict_proba(B)[:, 1])

print("All KNN checks passed")
