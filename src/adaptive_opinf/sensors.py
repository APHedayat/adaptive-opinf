"""Sparse sensor arrays and the field reconstruction used by the sensor correction."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def periodic_laplacian(nx, ny, dx, dy):
    """Five-point Laplacian (sign flipped, so positive semi-definite) on a
    doubly periodic nx-by-ny grid, states flattened in C order from (ny, nx)."""
    n = nx * ny
    ind = np.arange(n)
    iy, ix = ind // nx, ind % nx
    ip, im = iy * nx + (ix + 1) % nx, iy * nx + (ix - 1) % nx
    jp, jm = ((iy + 1) % ny) * nx + ix, ((iy - 1) % ny) * nx + ix
    vals = np.concatenate([np.full(n, 2 / dx**2 + 2 / dy**2),
                           np.full(n, -1 / dx**2), np.full(n, -1 / dx**2),
                           np.full(n, -1 / dy**2), np.full(n, -1 / dy**2)])
    rows = np.concatenate([ind] * 5)
    cols = np.concatenate([ind, ip, im, jp, jm])
    return sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()


class SensorArray:
    """p point sensors on a field of size n.

    Parameters
    ----------
    n : size of the full state.
    n_sensors : number of sensors p (p >= n means every point is observed).
    laplacian : (n, n) sparse matrix used to regularize the reconstruction.
    resample : if True the locations are redrawn at every reading.
    seed : seed of the placement.
    """

    def __init__(self, n, n_sensors, laplacian, resample=False, seed=0):
        self.n = int(n)
        self.p = min(int(n_sensors), self.n)
        self.L = laplacian
        self.resample = resample
        self.seed = seed
        self.reset()

    def reset(self, seed=None):
        """Restart the placement stream (a resampled array becomes reproducible)."""
        self._rng = np.random.default_rng(self.seed if seed is None else seed)
        self._draw()

    def _draw(self):
        if self.p >= self.n:
            self.idx = np.arange(self.n)
        else:
            self.idx = np.sort(self._rng.choice(self.n, size=self.p, replace=False))
        mask = np.zeros(self.n)
        mask[self.idx] = 1.0
        self._M = sp.diags(mask, format="csr")

    def read(self, q_true, noise=0.0, rng=None):
        """Readings at the sensor locations, with Gaussian noise of standard
        deviation noise * std(q_true)."""
        if self.resample:
            self._draw()
        y = np.asarray(q_true)[self.idx].copy()
        if noise > 0:
            y += rng.normal(0.0, noise * float(np.std(q_true)), size=y.size)
        return y

    def reconstruct(self, y, q_prior, beta, tol=1e-8, maxiter=1500, shift=1e-8):
        """q = q_prior + argmin_d ||S(q_prior + d) - y||^2 + beta ||grad d||^2."""
        if beta <= 0 and self.p == self.n:
            q = q_prior.copy()
            q[self.idx] = y
            return q
        rhs = np.zeros(self.n)
        rhs[self.idx] = y - q_prior[self.idx]
        A = (self._M + beta * self.L + shift * sp.eye(self.n, format="csr")).tocsr()
        pre = sp.diags(1.0 / A.diagonal(), format="csr")
        d, _ = spla.cg(A, rhs, rtol=tol, maxiter=maxiter, M=pre)
        return q_prior + d


def calibrate_beta(sensors, snapshots, noise, n_repeats=1, seed=100, betas=None):
    """Choose beta offline, on the training snapshots only.

    Each training snapshot is reconstructed from its readings with the previous
    snapshot as the prior, and the beta with the smallest total error wins.
    n_repeats > 1 averages over several placements of a resampled array.
    """
    if betas is None:
        betas = [0.0] + list(10.0 ** np.arange(-10, -0.5, 0.5))
    best_err, best_beta = np.inf, 0.0
    for beta in betas:
        err = 0.0
        for rep in range(n_repeats):
            for k in range(1, snapshots.shape[1]):
                rng = np.random.default_rng(seed + 977 * rep + k)
                y = sensors.read(snapshots[:, k], noise, rng)
                q = sensors.reconstruct(y, snapshots[:, k - 1], beta)
                err += float(np.linalg.norm(q - snapshots[:, k]) ** 2)
        if err < best_err:
            best_err, best_beta = err, beta
    return best_beta
