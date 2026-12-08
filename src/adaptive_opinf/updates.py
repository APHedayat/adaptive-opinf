"""Operator updates: how the learned operator follows a basis change.

After every basis update the model has to be carried into the new coordinates
(transport) and, for the recursive rules, refreshed with the new pair.

Every rule has the same two methods:

    start(model, train_pairs)             called once, after the offline fit
    update(model, T, pairs, history, Phi) called at every correction; it
                                          overwrites model.O in place

T is the transition matrix Phi_new^T Phi_old, pairs holds the new reduced pair
(a_prev, a_next, u) in the new basis, history the stored full-order pairs and
Phi the new basis.
"""
import numpy as np

from .features import feature_map, features


def transport_maps(T, model):
    """H = H(T) and H^{-1} = H(T^+), the feature maps induced by a basis change."""
    H = feature_map(T, model.quadratic, model.n_inputs)
    Hinv = feature_map(np.linalg.pinv(T), model.quadratic, model.n_inputs)
    return H, Hinv


class OperatorUpdate:
    def start(self, model, train_pairs):
        pass

    def update(self, model, T, pairs, history, Phi):
        raise NotImplementedError


# ----------------------------------------------------------------------------
# Recursive least squares
# ----------------------------------------------------------------------------
class RLS(OperatorUpdate):
    """Recursive least squares across evolving subspaces.

    Parameters
    ----------
    transport : 'oblique'    (O' = T O H^T,    P' = H P H^T) or
                'orthogonal' (O' = T O H^{-1}, P' = H^{-T} P H^{-1}).
    sqrt : True stores the square-root factor L (P = L L^T), False stores P.
    forgetting : forgetting factor lambda in (0, 1].
    delta : prior scale, P_0 = delta I.
    ridge : prediction ridge epsilon. None (or 0) switches it off.
    rescale : optional safeguard that rescales the memory when its information
              norm drifts more than 1e3 times away from its initial value.
    """

    def __init__(self, transport="oblique", sqrt=True, forgetting=1.0, delta=1.0,
                 ridge=None, rescale=False):
        if transport not in ("oblique", "orthogonal"):
            raise ValueError("transport must be 'oblique' or 'orthogonal'")
        if not (0 < forgetting <= 1) or delta <= 0:
            raise ValueError("need 0 < forgetting <= 1 and delta > 0")
        self.transport = transport
        self.sqrt = sqrt
        self.forgetting = forgetting
        self.delta = delta
        self.ridge = ridge or 0.0
        self.rescale = rescale

    def start(self, model, train_pairs):
        self.O = model.O.copy()                    # the unregularized RLS estimate
        d = self.O.shape[1]
        self.P = None if self.sqrt else self.delta * np.eye(d)
        self.L = np.sqrt(self.delta) * np.eye(d) if self.sqrt else None
        self._target = np.sqrt(d) / self.delta

    @property
    def memory(self):
        """The inverse-information matrix P."""
        return self.L @ self.L.T if self.sqrt else self.P

    def _transport(self, T, H, Hinv):
        M = H if self.transport == "oblique" else Hinv.T
        self.O = T @ self.O @ (H.T if self.transport == "oblique" else Hinv)
        if self.sqrt:
            self.L = M @ self.L
        else:
            self.P = M @ self.P @ M.T
        if self.rescale:
            s = np.linalg.svd(self.L if self.sqrt else self.P, compute_uv=False)
            info = np.linalg.norm(s**-2 if self.sqrt else 1.0 / s)
            if info > 1e3 * self._target or info < 1e-3 * self._target:
                scale = info / self._target
                if self.sqrt:
                    self.L *= np.sqrt(scale)
                else:
                    self.P *= scale

    def _assimilate(self, f, z):
        lam = self.forgetting
        if self.sqrt:
            # one QR of a (d+1) x (d+1) array gives the gain and the new factor
            d = self.O.shape[1]
            A = np.zeros((d + 1, d + 1))
            A[0, 0] = np.sqrt(lam)
            A[0, 1:] = f @ self.L
            A[1:, 1:] = self.L
            low = np.linalg.qr(A.T)[1].T
            gain = low[1:, 0] / low[0, 0]
            self.O += np.outer(z - self.O @ f, gain)
            self.L = low[1:, 1:] / np.sqrt(lam)
        else:
            Pf = self.P @ f
            gain = Pf / (lam + f @ Pf)
            self.O += np.outer(z - self.O @ f, gain)
            self.P = (self.P - np.outer(gain, Pf)) / lam

    def _predictor(self):
        # O_reg = O (I + eps P)^{-1}; only the prediction is regularized
        if self.ridge == 0:
            return self.O.copy()
        if self.sqrt:
            U, s, _ = np.linalg.svd(self.L, full_matrices=False)
            return (self.O @ U / (1 + self.ridge * s * s)) @ U.T
        d = self.O.shape[1]
        return np.linalg.solve((np.eye(d) + self.ridge * self.P).T, self.O.T).T

    def update(self, model, T, pairs, history, Phi):
        H, Hinv = transport_maps(T, model)
        if not np.all(np.isfinite(Hinv)):
            return
        self._transport(T, H, Hinv)
        for a_prev, a_next, u in pairs:
            self._assimilate(features(a_prev, model.quadratic, u), a_next)
        O = self._predictor()
        if np.all(np.isfinite(O)):
            model.O = O


# ----------------------------------------------------------------------------
# Baselines (Appendix B of the paper)
# ----------------------------------------------------------------------------
class TransportOnly(OperatorUpdate):
    """Carry the operator into the new basis and learn nothing new."""

    def __init__(self, transport="orthogonal"):
        self.transport = transport

    def update(self, model, T, pairs, history, Phi):
        H, Hinv = transport_maps(T, model)
        O = T @ model.O @ (H.T if self.transport == "oblique" else Hinv)
        if np.all(np.isfinite(O)):
            model.O = O


def _window(history, window, Phi, model):
    hist = history[-window:]
    A_prev = Phi.T @ np.column_stack([h[0] for h in hist])
    A_next = Phi.T @ np.column_stack([h[1] for h in hist])
    U = np.column_stack([h[2] for h in hist]) if model.n_inputs else None
    return A_prev, A_next, U


class Refit(OperatorUpdate):
    """Refit the operator on the last `window` stored pairs, re-projected onto
    the current basis. The model's own regularization is used."""
    uses_history = True

    def __init__(self, window=20):
        self.window = int(window)

    def update(self, model, T, pairs, history, Phi):
        if not history:
            return
        A_prev, A_next, U = _window(history, self.window, Phi, model)
        if np.all(np.isfinite(A_prev)) and np.all(np.isfinite(A_next)):
            O_old = model.O
            try:
                model.fit(A_prev, A_next, U)
            except np.linalg.LinAlgError:
                model.O = O_old


class TransportRefit(OperatorUpdate):
    """Transport the operator, then refit on the window with a ridge centred on
    the transported operator instead of on zero."""
    uses_history = True

    def __init__(self, window=20, transport="orthogonal"):
        self.window = int(window)
        self.transport = transport

    def update(self, model, T, pairs, history, Phi):
        TransportOnly(self.transport).update(model, T, pairs, history, Phi)
        if not history:
            return
        A_prev, A_next, U = _window(history, self.window, Phi, model)
        D = model.feature_matrix(A_prev, U).T
        gam = model.gamma(Phi.shape[1])
        W = np.diag(np.broadcast_to(np.asarray(gam) ** 2, (D.shape[1],)))
        lhs = D.T @ D + W
        rhs = D.T @ A_next.T + W @ model.O.T
        if np.all(np.isfinite(lhs)) and np.all(np.isfinite(rhs)):
            O = np.linalg.lstsq(lhs, rhs, rcond=None)[0].T
            if np.all(np.isfinite(O)):
                model.O = O
