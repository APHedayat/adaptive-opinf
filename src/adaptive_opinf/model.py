"""Discrete polynomial OpInf model and its regularized least-squares fit."""
import numpy as np
import scipy.linalg as la

from .features import ckron, feature_dim, feature_matrix, quadratic_dim


def block_weights(r, quadratic, n_inputs, reg):
    """Diagonal of the Tikhonov matrix Gamma, one value per feature block.

    reg is a scalar (same value everywhere) or a dict with any of the keys
    'c', 'A', 'H', 'B' (constant, linear, quadratic and input blocks).
    """
    if not isinstance(reg, dict):
        reg = {"c": reg, "A": reg, "H": reg, "B": reg}
    blocks = [np.full(1, reg.get("c", 0.0)), np.full(r, reg.get("A", 0.0))]
    if quadratic:
        blocks.append(np.full(quadratic_dim(r), reg.get("H", 0.0)))
    blocks.append(np.full(int(n_inputs), reg.get("B", 0.0)))
    return np.concatenate(blocks)


def regularized_lstsq(D, Z, reg):
    """Solve  min_O ||D O^T - Z^T||^2 + ||Gamma O^T||^2  and return O (r, d).

    D is the (k, d) data matrix and Z the (r, k) targets. reg is either a scalar
    (Gamma = reg * I, solved through the SVD of D) or the diagonal of Gamma as an
    array (solved as a stacked least-squares problem).
    """
    if np.ndim(reg) == 0:
        U, s, Vt = la.svd(D, full_matrices=False, lapack_driver="gesdd")
        return ((Z @ U) * (s / (s**2 + reg**2))) @ Vt
    Dpad = np.vstack([D, np.diag(reg)])
    Zpad = np.vstack([Z.T, np.zeros((D.shape[1], Z.shape[0]))])
    return la.lstsq(Dpad, Zpad)[0].T


class OpInfModel:
    """Discrete OpInf model  a_{k+1} = O d(a_k, u_k).

    Parameters
    ----------
    quadratic : add the quadratic block (default is a linear-affine model).
    n_inputs : number of inputs m (0 for an autonomous model).
    reg : Tikhonov regularization, a scalar or a dict of block values
          {'c', 'A', 'H', 'B'}. These are the diagonal entries of Gamma, so the
          penalty is reg**2 times the squared operator entries.
    """

    def __init__(self, quadratic=False, n_inputs=0, reg=1e-8):
        self.quadratic = bool(quadratic)
        self.n_inputs = int(n_inputs)
        self.reg = reg
        self.O = None

    def dim(self, r):
        return feature_dim(r, self.quadratic, self.n_inputs)

    def gamma(self, r):
        """Tikhonov diagonal for a model of dimension r (scalar stays scalar)."""
        if isinstance(self.reg, dict):
            return block_weights(r, self.quadratic, self.n_inputs, self.reg)
        return float(self.reg)

    def feature_matrix(self, A, U=None):
        return feature_matrix(A, self.quadratic, U if self.n_inputs else None)

    def fit(self, A_prev, A_next, U=None):
        """Fit O from reduced pairs A_prev[:, j] -> A_next[:, j], driven by U[:, j]."""
        U = np.atleast_2d(U) if self.n_inputs else None
        D = self.feature_matrix(A_prev, U).T
        self.O = regularized_lstsq(D, A_next, self.gamma(A_prev.shape[0]))
        return self

    def step(self, a, u=None):
        """One reduced step, c + A a (+ H a(2)) (+ B u), summed term by term."""
        r = a.shape[0]
        O = self.O
        out = np.zeros_like(a)
        out += O[:, 0]
        out += O[:, 1:1 + r] @ a
        j = 1 + r
        if self.quadratic:
            q = r * (r + 1) // 2
            out += O[:, j:j + q] @ ckron(a)
            j += q
        if self.n_inputs:
            out += O[:, j:] @ np.atleast_1d(u)
        return out

    def copy(self):
        m = OpInfModel(self.quadratic, self.n_inputs, self.reg)
        m.O = None if self.O is None else self.O.copy()
        return m
