import numpy as np


def normalize_vector(v):
    v = np.array(v, dtype="float32")
    norm = np.linalg.norm(v)
    if norm == 0:
        return v
    return v / norm
