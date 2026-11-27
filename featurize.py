"""Text -> fixed-size vector.

Shared by prep_data.py (offline) and router_tool.py (live), so training and
inference featurize text exactly the same way.

Pure NumPy on purpose: featurizing is data prep, not part of the model.
"""
import re
import zlib

import numpy as np

# A multiple of 128 fits TPU matmul tiles; odd sizes get padded internally.
N_FEATURES = 2048

_WORD = re.compile(r"[a-z0-9']+")


def tokens(text):
    """Lowercased words plus word bigrams ("set a timer" -> set, a, timer, set_a, a_timer)."""
    words = _WORD.findall(text.lower())
    bigrams = [f"{a}_{b}" for a, b in zip(words, words[1:])]
    return words + bigrams


def featurize(texts, n_features=N_FEATURES):
    """Hashed bag of words and bigrams -> float32 array of shape (len(texts), n_features)."""
    X = np.zeros((len(texts), n_features), dtype=np.float32)
    for i, text in enumerate(texts):
        for tok in tokens(text):
            # crc32, not Python's hash(): hash() is salted per process, so the
            # same word would land in a different column on every run.
            X[i, zlib.crc32(tok.encode()) % n_features] += 1.0
    X = np.log1p(X)                                    # damp repeated words
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-6)  # unit length
    return X
