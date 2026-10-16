"""1-D viscous Burgers equation, u_t + u u_x = nu u_xx, periodic on [0, L).

First-order upwind convection, backward Euler, Newton iterations.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


class Burgers:
    def __init__(self, N=1000, L=1.0, nu=0.01, dt=1e-3, tol=1e-8, max_iter=10):
        self.N, self.L, self.nu, self.dt = N, L, nu, dt
        self.tol, self.max_iter = tol, max_iter
        self.dx = L / N
        self.x = np.linspace(0, L, N, endpoint=False)

    def initial_condition(self, width=0.1):
        """A Gaussian bump that steepens into a travelling front."""
        return np.exp(-0.5 * ((self.x - self.L / 2) / width) ** 2)

    def _residual(self, u, u_old):
        up, um = np.roll(u, -1), np.roll(u, 1)
        conv = np.where(u >= 0, u * (u - um), u * (up - u)) / self.dx
        diff = (up - 2 * u + um) / self.dx**2
        return u - u_old + self.dt * (conv - self.nu * diff)

    def _jacobian(self, u):
        dx, dt, nu = self.dx, self.dt, self.nu
        up, um = np.roll(u, -1), np.roll(u, 1)
        pos = u >= 0
        d0 = 1 + dt * (np.where(pos, (2 * u - um) / dx, (up - 2 * u) / dx) + 2 * nu / dx**2)
        dp = dt * (np.where(pos, 0.0, u / dx) - nu / dx**2)
        dm = dt * (np.where(pos, -u / dx, 0.0) - nu / dx**2)
        return sp.diags([d0, np.roll(dp, 1), np.roll(dm, -1)], [0, 1, -1],
                        shape=(self.N, self.N), format="csr")

    def step(self, u_old, t=0.0):
        u = np.array(u_old, dtype=float, copy=True)
        for _ in range(self.max_iter):
            res = self._residual(u, u_old)
            if np.linalg.norm(res) < self.tol:
                break
            u += spla.spsolve(self._jacobian(u), -res)
        return u

    def simulate(self, u0, n_steps, t0=0.0):
        """Trajectory (N, n_steps+1)."""
        Q = np.empty((self.N, n_steps + 1))
        Q[:, 0] = u0
        t = t0
        for k in range(n_steps):
            Q[:, k + 1] = self.step(Q[:, k], t)
            t += self.dt
        return Q
