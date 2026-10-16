"""Static (non-adaptive) OpInf, the baseline of every comparison."""
import numpy as np

from .model import OpInfModel
from .pod import pod_basis


def guard_reference(a0, train_scale):
    """Norm the divergence guard compares against. A run that starts from rest
    (a0 = 0) falls back to the largest reduced state seen in training."""
    ref = float(np.linalg.norm(a0))
    if ref <= 1e-12:
        ref = train_scale
    return max(ref, 1e-12)


class StaticOpInf:
    """POD basis plus an OpInf model, both fitted once and then frozen.

    Parameters
    ----------
    r : reduced dimension.
    model : an OpInfModel (its form, inputs and regularization are used as is).
    blowup : divergence guard; a reduced step whose norm exceeds blowup times the
             reference norm is rejected and the previous state is kept.
    """

    def __init__(self, r, model=None, blowup=1e3):
        self.r = int(r)
        self.model = model if model is not None else OpInfModel()
        self.blowup = blowup

    def fit(self, snapshots, inputs=None, basis=None):
        """snapshots (N, M); inputs[:, j] drives snapshot j -> j+1."""
        self.Phi = basis if basis is not None else pod_basis(snapshots, self.r)[0]
        A = self.Phi.T @ snapshots
        self._scale = float(np.max(np.linalg.norm(A, axis=0)))
        U = None if inputs is None else np.atleast_2d(inputs)[:, :A.shape[1] - 1]
        self.model.fit(A[:, :-1], A[:, 1:], U)
        return self

    def predict(self, q0, n_steps, inputs=None):
        """March n_steps from the full state q0. Returns the trajectory (N, n_steps+1)."""
        a = self.Phi.T @ q0
        ref = guard_reference(a, self._scale)
        U = None if inputs is None else np.atleast_2d(inputs)
        traj = np.empty((self.r, n_steps + 1))
        traj[:, 0] = a
        for k in range(n_steps):
            a_new = self.model.step(a, None if U is None else U[:, k])
            if np.all(np.isfinite(a_new)) and np.linalg.norm(a_new) <= self.blowup * ref:
                a = a_new
            traj[:, k + 1] = a
        return self.Phi @ traj
