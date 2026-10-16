"""Polynomial feature maps of OpInf and how they change under a basis change.

The discrete model is  a_{k+1} = O d(a_k, u_k)  with features

    d(a, u) = [1; a; a(2); u]

where a(2) is the compressed (non-redundant) quadratic term a_i a_j, i >= j.
"""
import numpy as np


def quadratic_dim(r):
    return r * (r + 1) // 2


def feature_dim(r, quadratic=False, n_inputs=0):
    """Number of features d = 1 + r (+ r(r+1)/2) (+ m)."""
    return 1 + r + (quadratic_dim(r) if quadratic else 0) + int(n_inputs)


_IJ = {}


def _ij(r):
    # index pairs (i, j), i >= j, in the order used by ckron
    if r not in _IJ:
        I, J = np.tril_indices(r)
        _IJ[r] = (I, J)
    return _IJ[r]


def ckron(a):
    """Compressed Kronecker square: [a_i a_j for i in range(r) for j <= i].

    Works on a vector (r,) or on columns of a matrix (r, k).
    """
    a = np.asarray(a)
    I, J = _ij(a.shape[0])
    return a[I] * a[J]


def features(a, quadratic=False, u=None):
    """Feature vector d(a, u) for a single reduced state a (r,)."""
    blocks = [np.ones(1), np.atleast_1d(a)]
    if quadratic:
        blocks.append(ckron(np.atleast_1d(a)))
    if u is not None:
        blocks.append(np.atleast_1d(np.asarray(u, dtype=float)).ravel())
    return np.concatenate(blocks)


def feature_matrix(A, quadratic=False, U=None):
    """Feature matrix with columns d(a_j, u_j), for reduced states A (r, k)."""
    blocks = [np.ones((1, A.shape[1])), A]
    if quadratic:
        blocks.append(ckron(A))
    if U is not None:
        blocks.append(np.atleast_2d(np.asarray(U, dtype=float)))
    return np.vstack(blocks)


def quadratic_map(T):
    """Matrix M with ckron(T a) = M ckron(a) for every a."""
    I, J = _ij(T.shape[0])
    prod = T[I[:, None], I[None, :]] * T[J[:, None], J[None, :]]
    cross = T[I[:, None], J[None, :]] * T[J[:, None], I[None, :]]
    return np.where(I[None, :] != J[None, :], prod + cross, prod)


def feature_map(T, quadratic=False, n_inputs=0):
    """Block-diagonal H(T) with d(T a, u) = H(T) d(a, u).

    The constant and the input blocks are unchanged by a basis change.
    """
    r = T.shape[0]
    d = feature_dim(r, quadratic, n_inputs)
    H = np.eye(d)
    H[1:1 + r, 1:1 + r] = T
    if quadratic:
        q = quadratic_dim(r)
        H[1 + r:1 + r + q, 1 + r:1 + r + q] = quadratic_map(T)
    return H
