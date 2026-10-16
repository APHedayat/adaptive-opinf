"""Adaptive operator inference (Algorithm 1 of the paper)."""
import numpy as np

from .model import OpInfModel
from .pod import pod_basis
from .static import guard_reference
from .trackers import ISVD
from .updates import RLS


class AdaptiveOpInf:
    """OpInf ROM whose basis and operator are adapted online.

    Every zs reduced steps the correction supplies one full-order state. The
    basis is updated from it by the tracker, the operator is carried into the
    new basis and refreshed by the operator update, and the ROM continues.

    Parameters
    ----------
    r : reduced dimension.
    correction : a correction source (CoarseFOM, ROMInitialized, SensorCorrection
                 or your own).
    model : OpInfModel (form, inputs, Tikhonov regularization of the offline fit).
    tracker : subspace tracker (default ISVD).
    operator_update : operator update rule (default RLS with operator projection
                      and the square-root realization).
    zs : number of reduced steps between corrections.
    dt : time step, only used to tell the correction solver the current time.
    t0 : initial time.
    reset_state : if True the reduced state is reset to the correction state
                  after every correction, otherwise it is only re-projected.
    n_seed_pairs : training pairs that seed the window of the refit baselines.
    start, stop : corrections happen only for start < k < stop.
    blowup : divergence guard of the reduced step (see StaticOpInf).
    """

    def __init__(self, r, correction, model=None, tracker=None, operator_update=None,
                 zs=5, dt=1.0, t0=0.0, reset_state=False, n_seed_pairs=1,
                 start=0, stop=np.inf, blowup=1e3):
        self.r = int(r)
        self.correction = correction
        self.model = model if model is not None else OpInfModel()
        self.tracker = tracker if tracker is not None else ISVD()
        self.operator_update = operator_update if operator_update is not None else RLS()
        self.zs = int(zs)
        self.dt, self.t0 = dt, t0
        self.reset_state = reset_state
        self.n_seed_pairs = int(n_seed_pairs)
        self.start, self.stop = start, stop
        self.blowup = blowup

    # ------------------------------------------------------------------ offline
    def fit(self, snapshots, inputs=None, basis=None):
        """Offline stage: POD basis, OpInf fit, and the starting state of the
        tracker and of the operator update.

        snapshots : training snapshots (N, M).
        inputs : (m, M) with inputs[:, j] driving snapshot j -> j+1.
        basis : optional (Phi, S) to use instead of the POD of the snapshots.
        """
        self._snaps = np.asarray(snapshots)
        self._U = None if inputs is None else np.atleast_2d(inputs)
        self._Phi0, self._S0 = basis if basis is not None else pod_basis(self._snaps, self.r)
        A = self._Phi0.T @ self._snaps
        self._scale = float(np.max(np.linalg.norm(A, axis=0)))
        U = None if self._U is None else self._U[:, :A.shape[1] - 1]
        self.model.fit(A[:, :-1], A[:, 1:], U)
        self._O0 = self.model.O.copy()
        return self

    def _restart(self):
        # every prediction starts from the offline model
        self.Phi = self._Phi0.copy()
        self.model.O = self._O0.copy()
        M = self._snaps.shape[1]
        self.tracker.start(self.Phi, self._S0, self._snaps)
        pairs = [(self._snaps[:, j], self._snaps[:, j + 1],
                  None if self._U is None else self._U[:, j]) for j in range(M - 1)]
        self.operator_update.start(self.model, pairs)
        return pairs[-self.n_seed_pairs:] if self.n_seed_pairs > 0 else []

    # ------------------------------------------------------------------- online
    def _step(self, a, u):
        a_new = self.model.step(a, u)
        if not np.all(np.isfinite(a_new)) or np.linalg.norm(a_new) > self.blowup * self._ref:
            return a.copy()
        return a_new

    def predict(self, q0, n_steps, inputs=None):
        """Run the adaptive ROM from the full state q0 for n_steps.

        inputs : (m, n_steps) with inputs[:, k] driving step k -> k+1.
        Returns the reduced trajectory lifted to full order, shape (N, n_steps+1).
        """
        history = self._restart()
        keep_history = getattr(self.operator_update, "uses_history", False)
        U = None if inputs is None else np.atleast_2d(inputs)
        a = self.Phi.T @ q0
        self._ref = guard_reference(a, self._scale)
        Q = np.empty((self.Phi.shape[0], n_steps + 1))
        Q[:, 0] = self.Phi @ a
        self.correction.reset(Q[:, 0], self.t0, self.dt, self.zs)

        for k in range(1, n_steps + 1):
            u = None if U is None else U[:, k - 1]
            a_new = self._step(a, u)
            q_pred = self.Phi @ a_new
            Q[:, k] = q_pred
            if k % self.zs != 0 or not (self.start < k < self.stop):
                a = a_new
                continue

            # one correction, one basis update, one operator update
            q_corr = self.correction(k, Q[:, k - 1], q_pred)
            Phi_old = self.Phi
            self.Phi = self.tracker.update(Phi_old, q_corr, a_new)
            T = self.Phi.T @ Phi_old
            if keep_history:
                history.append((Q[:, k - 1].copy(), q_corr.copy(), u))
            pairs = [(self.Phi.T @ Q[:, k - 1], self.Phi.T @ q_corr, u)]
            if np.all(np.isfinite(T)) and np.all(np.isfinite(np.linalg.pinv(T))):
                self.operator_update.update(self.model, T, pairs, history, self.Phi)

            if self.reset_state:
                a = self.Phi.T @ q_corr
                Q[:, k] = q_corr
            else:
                a = self.Phi.T @ q_pred
        return Q

    @property
    def n_corrections(self):
        """Number of corrections (FOM solves or sensor readings) in the last run."""
        return self.correction.calls
