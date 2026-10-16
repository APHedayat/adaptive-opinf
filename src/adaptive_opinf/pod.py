"""Proper orthogonal decomposition."""
import numpy as np


def pod_basis(snapshots, r):
    """Leading r left singular vectors of the snapshot matrix (N, k).

    Returns the basis Phi (N, r) and its singular values (r,).
    """
    U, s, _ = np.linalg.svd(snapshots, full_matrices=False)
    return U[:, :r], s[:r]
