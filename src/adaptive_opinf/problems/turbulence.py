"""2-D forced turbulence on the unit torus, the Navier-Stokes benchmark of the
Fourier neural operator paper (Li et al., 2021):

    w_t + u . grad(w) = nu Lap(w) + f,   f = 0.1 (sin 2 pi (x + y) + cos 2 pi (x + y))

Crank-Nicolson advection (central differences), backward Euler diffusion, a
fixed number of Picard iterations and a spectral Poisson solve. The initial
vorticity is a Gaussian random field. Vorticity is flattened in C order.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


class ForcedTurbulence:
    def __init__(self, nx=128, ny=128, L=1.0, nu=3e-4, dt=5e-3, forcing_amp=0.1,
                 picard_iters=2, tol=1e-8):
        self.nx, self.ny, self.N = nx, ny, nx * ny
        self.L, self.nu, self.dt = L, nu, dt
        self.picard_iters, self.tol = picard_iters, tol
        self.dx, self.dy = L / nx, L / ny
        x = np.linspace(0, L, nx, endpoint=False)
        y = np.linspace(0, L, ny, endpoint=False)
        self.X, self.Y = np.meshgrid(x, y)
        kx = 2 * np.pi * np.fft.fftfreq(nx, d=self.dx)
        ky = 2 * np.pi * np.fft.fftfreq(ny, d=self.dy)
        KXf, KYf = np.meshgrid(kx, ky)
        self.K2 = KXf**2 + KYf**2
        kx[nx // 2] = 0.0                     # keep the Nyquist mode real
        ky[ny // 2] = 0.0
        self.KX, self.KY = np.meshgrid(kx, ky)
        self.K2inv = np.zeros_like(self.K2)
        self.K2inv[self.K2 > 0] = 1.0 / self.K2[self.K2 > 0]
        self.f = (forcing_amp * (np.sin(2 * np.pi * (self.X + self.Y))
                                 + np.cos(2 * np.pi * (self.X + self.Y)))).ravel()
        i = np.arange(self.N)
        iy, ix = i // nx, i % nx
        self.rows = i
        self.ip, self.im = iy * nx + (ix + 1) % nx, iy * nx + (ix - 1) % nx
        self.jp, self.jm = ((iy + 1) % ny) * nx + ix, ((iy - 1) % ny) * nx + ix
        dx2, dy2 = self.dx**2, self.dy**2
        self.Lap = sp.coo_matrix(
            (np.concatenate([np.full(self.N, -2 / dx2 - 2 / dy2),
                             np.full(self.N, 1 / dx2), np.full(self.N, 1 / dx2),
                             np.full(self.N, 1 / dy2), np.full(self.N, 1 / dy2)]),
             (np.concatenate([i] * 5), np.concatenate([i, self.ip, self.im, self.jp, self.jm]))),
            shape=(self.N, self.N)).tocsr()
        self.I = sp.identity(self.N, format="csr")

    def initial_condition(self, seed=0, rms=2.0):
        """Gaussian random field with covariance 7^1.5 (-Lap + 49)^-2.5, scaled to rms."""
        rng = np.random.default_rng(seed)
        xi = np.fft.fft2(rng.standard_normal((self.ny, self.nx)))
        spec = 7.0**1.5 * (self.K2 + 49.0) ** (-2.5)
        w = np.real(np.fft.ifft2(np.sqrt(spec * self.N) * xi))
        w -= w.mean()
        if rms is not None:
            w *= rms / w.std()
        return w.ravel()

    def velocity(self, w):
        ph = np.fft.fft2(w.reshape(self.ny, self.nx)) * self.K2inv
        return np.real(np.fft.ifft2(1j * self.KY * ph)), np.real(np.fft.ifft2(-1j * self.KX * ph))

    def _advection(self, u, v):
        cx, cy = 1 / (2 * self.dx), 1 / (2 * self.dy)
        return sp.coo_matrix(
            (np.concatenate([u * cx, -u * cx, v * cy, -v * cy]),
             (np.concatenate([self.rows] * 4), np.concatenate([self.ip, self.im, self.jp, self.jm]))),
            shape=(self.N, self.N)).tocsr()

    def step(self, w_old, t=0.0):
        w_prev = np.asarray(w_old, dtype=float).ravel()
        w = w_prev
        wf = w_prev.copy()
        for _ in range(self.picard_iters):
            u, v = self.velocity(wf)
            A = self._advection(u.ravel(), v.ravel())
            M = (self.I / self.dt + 0.5 * A - self.nu * self.Lap).tocsc()
            try:
                w_new = spla.splu(M).solve((self.I / self.dt - 0.5 * A) @ w_prev + self.f)
            except Exception:
                break
            if not np.all(np.isfinite(w_new)):
                break
            change = np.linalg.norm(w_new - w)
            w = wf = w_new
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
