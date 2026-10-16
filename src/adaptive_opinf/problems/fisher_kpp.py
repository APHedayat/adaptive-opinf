"""2-D Fisher-KPP front carried by solid-body rotation, on the periodic box.

    u_t + c . grad(u) = nu Lap(u) + rho u (1 - u),   c = omega (-(y - Ly/2), x - Lx/2)

Upwind advection, backward Euler, Newton iterations. States are flattened in C
order from (ny, nx).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


class FisherKPP:
    def __init__(self, nx=64, ny=64, Lx=1.0, Ly=1.0, nu=1e-3, rho=6.0, omega=3.0,
                 dt=1e-3, tol=1e-8, max_iter=10):
        self.nx, self.ny, self.N = nx, ny, nx * ny
        self.Lx, self.Ly = Lx, Ly
        self.nu, self.rho, self.omega, self.dt = nu, rho, omega, dt
        self.tol, self.max_iter = tol, max_iter
        self.dx, self.dy = Lx / nx, Ly / ny
        x = np.linspace(0, Lx, nx, endpoint=False)
        y = np.linspace(0, Ly, ny, endpoint=False)
        self.X, self.Y = np.meshgrid(x, y)
        self.cx = (-omega * (self.Y - 0.5 * Ly)).ravel()
        self.cy = (omega * (self.X - 0.5 * Lx)).ravel()
        i = np.arange(self.N)
        iy, ix = i // nx, i % nx
        self.ip, self.im = iy * nx + (ix + 1) % nx, iy * nx + (ix - 1) % nx
        self.jp, self.jm = ((iy + 1) % ny) * nx + ix, ((iy - 1) % ny) * nx + ix

    def initial_condition(self):
        """Two off-centre blobs, so that the rotation moves the front around."""
        def periodic(d, L):
            return (d + 0.5 * L) % L - 0.5 * L
        dx1, dy1 = periodic(self.X - 0.30, self.Lx), periodic(self.Y - 0.50, self.Ly)
        dx2, dy2 = periodic(self.X - 0.68, self.Lx), periodic(self.Y - 0.36, self.Ly)
        u = 0.95 * np.exp(-0.5 * ((dx1 / 0.09) ** 2 + (dy1 / 0.09) ** 2))
        u += 0.55 * np.exp(-0.5 * ((dx2 / 0.06) ** 2 + (dy2 / 0.10) ** 2))
        return np.clip(u, 0.0, 1.0).ravel()

    def _flux(self, u):
        up, um, vp, vm = u[self.ip], u[self.im], u[self.jp], u[self.jm]
        ux = np.where(self.cx >= 0, (u - um) / self.dx, (up - u) / self.dx)
        uy = np.where(self.cy >= 0, (u - vm) / self.dy, (vp - u) / self.dy)
        lap = (up - 2 * u + um) / self.dx**2 + (vp - 2 * u + vm) / self.dy**2
        return self.cx * ux + self.cy * uy - self.nu * lap - self.rho * u * (1 - u)

    def _jacobian(self, u):
        dt, nu, dx, dy = self.dt, self.nu, self.dx, self.dy
        px, py = self.cx >= 0, self.cy >= 0
        d0 = 1 + dt * (np.where(px, self.cx / dx, -self.cx / dx)
                       + np.where(py, self.cy / dy, -self.cy / dy)
                       + 2 * nu / dx**2 + 2 * nu / dy**2 - self.rho * (1 - 2 * u))
        a_ip = dt * (np.where(px, 0.0, self.cx / dx) - nu / dx**2)
        a_im = dt * (np.where(px, -self.cx / dx, 0.0) - nu / dx**2)
        a_jp = dt * (np.where(py, 0.0, self.cy / dy) - nu / dy**2)
        a_jm = dt * (np.where(py, -self.cy / dy, 0.0) - nu / dy**2)
        rows = np.arange(self.N)
        return sp.coo_matrix(
            (np.concatenate([d0, a_ip, a_im, a_jp, a_jm]),
             (np.concatenate([rows] * 5),
              np.concatenate([rows, self.ip, self.im, self.jp, self.jm]))),
            shape=(self.N, self.N)).tocsr()

    def step(self, u_old, t=0.0):
        u_old = np.asarray(u_old, dtype=float)
        u = u_old.copy()
        for _ in range(self.max_iter):
            res = u - u_old + self.dt * self._flux(u)
            if np.linalg.norm(res) < self.tol:
                break
            u = u + spla.spsolve(self._jacobian(u), -res)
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
