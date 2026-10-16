"""2-D rising thermals: Boussinesq equations in vorticity-temperature form, doubly periodic.

    w_t + u . grad(w) = nu Lap(w) + B dT/dx
    T_t + u . grad(T) = kappa Lap(T),   Lap(psi) = -w,   Pr = nu / kappa = 1

Crank-Nicolson for advection and buoyancy, backward Euler for diffusion, a
fixed number of Picard iterations and a spectral Poisson solve. The state is
q = [w; T_scale * T], each field flattened in C order from (ny, nx); T is
scaled so that the two fields have comparable norms.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


class Thermals:
    def __init__(self, nx=96, ny=128, Lx=1.5, Ly=2.0, nu=1.5e-3, Pr=1.0, B=1.0, dt=1e-2,
                 picard_iters=2, T_scale=20.0, tol=1e-8):
        self.nx, self.ny = nx, ny
        self.n = nx * ny
        self.N = 2 * self.n
        self.Lx, self.Ly = Lx, Ly
        self.nu, self.kappa, self.B, self.dt = nu, nu / Pr, B, dt
        self.picard_iters, self.T_scale, self.tol = picard_iters, T_scale, tol
        self.dx, self.dy = Lx / nx, Ly / ny
        x = np.linspace(0, Lx, nx, endpoint=False)
        y = np.linspace(0, Ly, ny, endpoint=False)
        self.X, self.Y = np.meshgrid(x, y)
        kx = 2 * np.pi * np.fft.fftfreq(nx, d=self.dx)
        ky = 2 * np.pi * np.fft.fftfreq(ny, d=self.dy)
        kx[nx // 2] = 0.0                     # keep the Nyquist mode real
        ky[ny // 2] = 0.0
        self.KX, self.KY = np.meshgrid(kx, ky)
        K2 = self.KX**2 + self.KY**2
        self.K2inv = np.zeros_like(K2)
        self.K2inv[K2 > 0] = 1.0 / K2[K2 > 0]
        i = np.arange(self.n)
        iy, ix = i // nx, i % nx
        self.rows = i
        self.ip, self.im = iy * nx + (ix + 1) % nx, iy * nx + (ix - 1) % nx
        self.jp, self.jm = ((iy + 1) % ny) * nx + ix, ((iy - 1) % ny) * nx + ix
        dx2, dy2 = self.dx**2, self.dy**2
        self.Lap = sp.coo_matrix(
            (np.concatenate([np.full(self.n, -2 / dx2 - 2 / dy2),
                             np.full(self.n, 1 / dx2), np.full(self.n, 1 / dx2),
                             np.full(self.n, 1 / dy2), np.full(self.n, 1 / dy2)]),
             (np.concatenate([i] * 5), np.concatenate([i, self.ip, self.im, self.jp, self.jm]))),
            shape=(self.n, self.n)).tocsr()
        self.I = sp.identity(self.n, format="csr")

    def initial_condition(self, radius=0.11, amp=1.0):
        """Two hot blobs at rest, offset in height and width."""
        def blob(xc, yc, rad, a):
            return a * np.exp(-(((self.X - xc) / rad) ** 2 + ((self.Y - yc) / rad) ** 2))
        T = (blob(0.42 * self.Lx, 0.30 * self.Ly, radius, amp)
             + blob(0.63 * self.Lx, 0.15 * self.Ly, 0.75 * radius, 0.85 * amp))
        return np.concatenate([np.zeros(self.n), (self.T_scale * T).ravel()])

    def vorticity(self, q):
        return np.asarray(q)[:self.n].reshape(self.ny, self.nx)

    def temperature(self, q):
        return np.asarray(q)[self.n:].reshape(self.ny, self.nx) / self.T_scale

    def velocity(self, w):
        ph = np.fft.fft2(w.reshape(self.ny, self.nx)) * self.K2inv
        return np.real(np.fft.ifft2(1j * self.KY * ph)), np.real(np.fft.ifft2(-1j * self.KX * ph))

    def _ddx(self, f):
        return np.real(np.fft.ifft2(1j * self.KX * np.fft.fft2(f.reshape(self.ny, self.nx)))).ravel()

    def _advection(self, u, v):
        cx, cy = 1 / (2 * self.dx), 1 / (2 * self.dy)
        return sp.coo_matrix(
            (np.concatenate([u * cx, -u * cx, v * cy, -v * cy]),
             (np.concatenate([self.rows] * 4), np.concatenate([self.ip, self.im, self.jp, self.jm]))),
            shape=(self.n, self.n)).tocsr()

    def step(self, q_old, t=0.0):
        q_prev = np.asarray(q_old, dtype=float).ravel()
        w_old, T_old = q_prev[:self.n], q_prev[self.n:]
        wf = w_old.copy()
        dTdx_old = self._ddx(T_old)
        q = q_prev
        for _ in range(self.picard_iters):
            u, v = self.velocity(wf)
            A = self._advection(u.ravel(), v.ravel())
            M = (self.I / self.dt + 0.5 * A - self.nu * self.Lap).tocsc()
            Rm = self.I / self.dt - 0.5 * A
            try:
                lu = spla.splu(M)                     # Pr = 1: one matrix for both fields
                T_new = lu.solve(Rm @ T_old)
                buoy = 0.5 * self.B * (dTdx_old + self._ddx(T_new)) / self.T_scale
                w_new = lu.solve(Rm @ w_old + buoy)
            except Exception:
                break
            if not (np.all(np.isfinite(w_new)) and np.all(np.isfinite(T_new))):
                break
            q_new = np.concatenate([w_new, T_new])
            change = np.linalg.norm(q_new - q)
            q, wf = q_new, w_new
            if change < self.tol:
                break
        return q if np.all(np.isfinite(q)) else q_prev

    def simulate(self, q0, n_steps, t0=0.0):
        """Trajectory (N, n_steps+1)."""
        Q = np.empty((self.N, n_steps + 1))
        Q[:, 0] = q0
        t = t0
        for k in range(n_steps):
            Q[:, k + 1] = self.step(Q[:, k], t)
            t += self.dt
        return Q
