"""Subspace trackers: how the reduced basis follows a new correction state.

Every tracker has the same two methods:

    start(Phi, S, snapshots)   called once, after the offline POD
    update(Phi, q, a) -> Phi   called at every correction with the correction
                               state q (N,) and the current reduced state a (r,)
"""
import numpy as np


def _orth(V):
    return np.linalg.qr(V, mode="reduced")[0]


class Tracker:
    def start(self, Phi, S, snapshots):
        pass

    def update(self, Phi, q, a):
        raise NotImplementedError


class ISVD(Tracker):
    """Incremental SVD with a forgetting factor on the old singular values.

    forgetting = 1 keeps the full history, smaller values forget it faster.
    """

    def __init__(self, forgetting=0.1, tol=1e-16):
        self.forgetting = forgetting
        self.tol = tol

    def start(self, Phi, S, snapshots):
        self.S = np.asarray(S, dtype=float).copy()

    def update(self, Phi, q, a):
        N, r = Phi.shape
        y = q.reshape(-1, 1)
        p = np.linalg.lstsq(Phi, y, rcond=None)[0]       # coordinates in the old basis
        res = y - Phi @ p
        rho = float(np.linalg.norm(res))
        if rho <= self.tol:
            rho, res_dir = 0.0, np.zeros((N, 1))
        else:
            res_dir = res / rho
        K = np.zeros((r + 1, r + 1))
        K[:r, :r] = np.diag(self.forgetting * self.S[:r])
        K[:r, r] = p.ravel()
        K[r, r] = rho
        Uk, s_new, _ = np.linalg.svd(K, full_matrices=False)
        V = (np.hstack([Phi, res_dir]) @ Uk)[:, :r]
        self.S = s_new[:r].copy()
        return _orth(V)


class Oja(Tracker):
    """Oja's rule with learning rate eta."""

    def __init__(self, eta=1.0):
        self.eta = eta

    def update(self, Phi, q, a):
        return _orth(Phi + self.eta * np.outer(q, q @ Phi))


class OneStep(Tracker):
    """Rank-one correction so that the basis reproduces the newest state."""

    def update(self, Phi, q, a):
        a = np.asarray(a).reshape(-1, 1)
        denom = (a.T @ a).item()
        if denom < 1e-12:
            return _orth(Phi.copy())
        return _orth(Phi + (q.reshape(-1, 1) - Phi @ a) @ a.T / denom)


class GROUSE(Tracker):
    """Geodesic step on the Grassmannian toward the newest state, step size eta."""

    def __init__(self, eta=1.0, eps=1e-10):
        self.eta = eta
        self.eps = eps

    def update(self, Phi, q, a):
        y = q.reshape(-1, 1)
        w = np.linalg.lstsq(Phi, y, rcond=None)[0].reshape(-1, 1)
        p = Phi @ w
        res = y - p
        wn, pn, rn = (np.linalg.norm(v) for v in (w, p, res))
        if min(wn, pn, rn) < self.eps:
            return Phi.copy()
        theta = self.eta * rn * pn
        step = (np.cos(theta) - 1.0) * p / pn + np.sin(theta) * res / rn
        return Phi + step @ w.T / wn


class PAST(Tracker):
    """PAST/PETRELS: recursive least squares on the basis with forgetting factor.

    least_squares=False is PAST (coordinates Phi^T q); True is PETRELS
    (least-squares coordinates). With fully observed states the two coincide
    while the basis is orthonormal.
    """

    def __init__(self, forgetting=0.98, delta=1e2, least_squares=False):
        self.forgetting = forgetting
        self.delta = delta
        self.least_squares = least_squares

    def start(self, Phi, S, snapshots):
        self.R = self.delta * np.eye(Phi.shape[1])

    def update(self, Phi, q, a):
        lam = self.forgetting
        y = q.reshape(-1, 1)
        w = (np.linalg.lstsq(Phi, y, rcond=None)[0].reshape(-1, 1)
             if self.least_squares else Phi.T @ y)
        Rw = self.R @ w
        beta = 1.0 + (w.T @ Rw).item() / lam
        v = Rw / lam
        R = self.R / lam - (v @ v.T) / beta
        self.R = 0.5 * (R + R.T)
        return _orth(Phi + (y - Phi @ w) @ (self.R @ w).T)


class WindowedSVD(Tracker):
    """POD of the most recent `window` states (seeded with the training snapshots)."""

    def __init__(self, window=20):
        self.window = int(window)

    def start(self, Phi, S, snapshots):
        if self.window < Phi.shape[1]:
            raise ValueError("the window must be at least the reduced dimension r")
        self.states = [s.copy() for s in np.asarray(snapshots).T]

    def update(self, Phi, q, a):
        self.states.append(q.copy())
        W = np.column_stack(self.states[-self.window:])
        return np.linalg.svd(W, full_matrices=False)[0][:, :Phi.shape[1]]


class Direct(Tracker):
    """Direct update: the window mapped through its reduced coordinates."""

    def __init__(self, window=20):
        self.window = int(window)

    def start(self, Phi, S, snapshots):
        if self.window < Phi.shape[1]:
            raise ValueError("the window must be at least the reduced dimension r")
        self.states = [s.copy() for s in np.asarray(snapshots).T]

    def update(self, Phi, q, a):
        self.states.append(q.copy())
        W = np.column_stack(self.states[-self.window:])
        V = W @ np.linalg.pinv(Phi.T @ W)
        return _orth(V[:, :Phi.shape[1]])
