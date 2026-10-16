"""Error measures used throughout the paper."""
import numpy as np


def relative_error(Q, Q_ref):
    """Relative accumulated error  ||Q - Q_ref||_F / ||Q_ref||_F  (columns are time steps)."""
    E = np.linalg.norm(np.asarray(Q) - Q_ref) / np.linalg.norm(Q_ref)
    return float(E) if np.isfinite(E) else np.inf


def error_history(Q, Q_ref):
    """Instantaneous error ||q_k - q_k^ref|| for every column k."""
    return np.linalg.norm(np.asarray(Q) - Q_ref, axis=0)


def projection_floor(Phi, Q_ref):
    """Best relative error any model could reach inside the fixed subspace span(Phi)."""
    return relative_error(Phi @ (Phi.T @ Q_ref), Q_ref)
