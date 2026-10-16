"""2-D incompressible Navier-Stokes (double shear layer), vorticity form, doubly periodic.

    w_t + u . grad(w) = (1/Re) Lap(w),   Lap(psi) = -w,   u = (psi_y, -psi_x)

Backward Euler linearized by a fixed number of Picard iterations (upwind
advection, sparse direct solves) and a spectral Poisson solve. Vorticity is
flattened in C order from (ny, nx).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


class ShearLayer:
    def __init__(self, nx=64, ny=64, L=2 * np.pi, Re=1000.0, dt=2e-2, picard_iters=3, tol=1e-8):
        self.nx, self.ny, self.N = nx, ny, nx * ny
        self.L, self.Re, self.nu, self.dt = L, Re, 1.0 / Re, dt
        self.picard_iters, self.tol = picard_iters, tol
        self.dx, self.dy = L / nx, L / ny
        x = np.linspace(0, L, nx, endpoint=False)
        y = np.linspace(0, L, ny, endpoint=False)
        self.X, self.Y = np.meshgrid(x, y)
        kx = 2 * np.pi * np.fft.fftfreq(nx, d=L / nx)
        ky = 2 * np.pi * np.fft.fftfreq(ny, d=L / ny)
        self.KX, self.KY = np.meshgrid(kx, ky)
        K2 = self.KX**2 + self.KY**2
        self.K2inv = np.zeros_like(K2)
        self.K2inv[K2 > 0] = 1.0 / K2[K2 > 0]
        i = np.arange(self.N)
        iy, ix = i // nx, i % nx
        self.rows = i
        self.ip, self.im = iy * nx + (ix + 1) % nx, iy * nx + (ix - 1) % nx
        self.jp, self.jm = ((iy + 1) % ny) * nx + ix, ((iy - 1) % ny) * nx + ix
        dx2, dy2 = self.dx**2, self.dy**2
        self.Lap = sp.coo_matrix(
            (np.concatenate([-2 / dx2 - 2 / dy2 + np.zeros(self.N),
                             np.full(self.N, 1 / dx2), np.full(self.N, 1 / dx2),
                             np.full(self.N, 1 / dy2), np.full(self.N, 1 / dy2)]),
             (np.concatenate([i] * 5), np.concatenate([i, self.ip, self.im, self.jp, self.jm]))),
            shape=(self.N, self.N)).tocsr()
        self.I = sp.identity(self.N, format="csr")

    def initial_condition(self, delta=0.08, eps=0.05):
        """Two shear layers with a small perturbation; they roll up and merge."""
        yl = self.Y / self.L
        u = np.where(yl <= 0.5, np.tanh((yl - 0.25) / delta), np.tanh((0.75 - yl) / delta))
        v = eps * np.sin(2 * np.pi * self.X / self.L)
        w = 1j * self.KX * np.fft.fft2(v) - 1j * self.KY * np.fft.fft2(u)
        return np.real(np.fft.ifft2(w)).ravel()

    def velocity(self, w):
        ph = np.fft.fft2(w.reshape(self.ny, self.nx)) * self.K2inv
        return np.real(np.fft.ifft2(1j * self.KY * ph)), np.real(np.fft.ifft2(-1j * self.KX * ph))

    def _advection(self, u, v):
        dx, dy = self.dx, self.dy
        px, py = u >= 0, v >= 0
        d0 = np.where(px, u / dx, -u / dx) + np.where(py, v / dy, -v / dy)
        vals = [d0, np.where(px, 0.0, u / dx), np.where(px, -u / dx, 0.0),
                np.where(py, 0.0, v / dy), np.where(py, -v / dy, 0.0)]
        return sp.coo_matrix(
            (np.concatenate(vals),
             (np.concatenate([self.rows] * 5),
              np.concatenate([self.rows, self.ip, self.im, self.jp, self.jm]))),
            shape=(self.N, self.N)).tocsr()

    def step(self, w_old, t=0.0):
        w_prev = np.asarray(w_old, dtype=float).ravel().copy()
        w = w_prev.copy()
        for _ in range(self.picard_iters):
            u, v = self.velocity(w)
            M = self.I + self.dt * (self._advection(u.ravel(), v.ravel()) - self.nu * self.Lap)
            try:
                w_new = spla.spsolve(M.tocsc(), w_prev)
            except Exception:
                break
            if not np.all(np.isfinite(w_new)):
                break
            change = np.linalg.norm(w_new - w)
            w = w_new
            if change < self.tol:
                break
        return w if np.all(np.isfinite(w)) else w_prev

    def simulate(self, w0, n_steps, t0=0.0):
        """Trajectory (N, n_steps+1)."""
        Q = np.empty((self.N, n_steps + 1))
        Q[:, 0] = w0
        t = t0
        for k in range(n_steps):
            Q[:, k + 1] = self.step(Q[:, k], t)
            t += self.dt
        return Q
