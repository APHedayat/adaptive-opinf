"""1-D FitzHugh-Nagumo system (Chaturantabut & Sorensen), the worked example of
Lift & Learn (Qian et al., 2020):

    eps s1_t = eps^2 s1_xx + f(s1) - s2 + c,   s2_t = b s1 - gamma s2 + c,
    f(s1) = s1 (s1 - 0.1)(1 - s1),   x in [0, 1],
    s1_x(0, t) = -g(t),  s1_x(1, t) = 0,   g(t) = 5e4 t^3 exp(-15 t).

Backward Euler with Newton on the coupled stiff system. The state is [s1; s2].
LiftedFHN gives the lifted coordinates [s1; s2; s1^2] in which the dynamics are
quadratic, and a solver that steps directly in those coordinates.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


class FitzHughNagumo:
    def __init__(self, nx=512, eps=0.015, b=0.5, gamma=2.0, c=0.05, dt=5e-3,
                 g_amp=5e4, g_rate=15.0, tol=1e-10, max_iter=20):
        self.nx, self.N = nx, 2 * nx
        self.eps, self.b, self.gamma, self.c, self.dt = eps, b, gamma, c, dt
        self.g_amp, self.g_rate = g_amp, g_rate
        self.tol, self.max_iter = tol, max_iter
        self.x = np.linspace(0.0, 1.0, nx)
        self.dx = self.x[1] - self.x[0]
        e = np.ones(nx)
        Lap = sp.diags([e[:-1], -2 * e, e[:-1]], [-1, 0, 1], format="lil") / self.dx**2
        Lap[0, 0], Lap[0, 1] = -2 / self.dx**2, 2 / self.dx**2      # Neumann at x = 0
        Lap[-1, -1], Lap[-1, -2] = -2 / self.dx**2, 2 / self.dx**2  # Neumann at x = 1
        self.Lap = Lap.tocsr()
        self.I = sp.identity(nx, format="csr")

    def g(self, t):
        """Boundary forcing; it fires once and is dead by t ~ 1.5."""
        return self.g_amp * t**3 * np.exp(-self.g_rate * t)

    def initial_condition(self):
        return np.zeros(self.N)

    def _f(self, s):
        return s * (s - 0.1) * (1.0 - s)

    def _df(self, s):
        return -3 * s**2 + 2.2 * s - 0.1

    def step(self, q, t=0.0):
        """One step from time t to t + dt (the forcing is taken at t + dt)."""
        dt, n = self.dt, self.nx
        q = np.asarray(q).ravel()
        s1o, s2o = q[:n], q[n:]
        s1, s2 = s1o.copy(), s2o.copy()
        bc = np.zeros(n)
        bc[0] = -2.0 * self.g(t + dt) / self.dx      # ghost-node Neumann inflow
        for _ in range(self.max_iter):
            r1 = (s1 - s1o) / dt - (self.eps * (self.Lap @ s1 + bc)
                                    + (self._f(s1) - s2 + self.c) / self.eps)
            r2 = (s2 - s2o) / dt - (self.b * s1 - self.gamma * s2 + self.c)
            if max(np.abs(r1).max(), np.abs(r2).max()) < self.tol:
                break
            J11 = self.I / dt - self.eps * self.Lap - sp.diags(self._df(s1) / self.eps)
            J12 = sp.diags(np.full(n, 1.0 / self.eps))
            J21 = sp.diags(np.full(n, -self.b))
            J22 = self.I / dt + sp.diags(np.full(n, self.gamma))
            J = sp.bmat([[J11, J12], [J21, J22]], format="csc")
            d = spla.spsolve(J, -np.concatenate([r1, r2]))
            if not np.all(np.isfinite(d)):
                break
            s1 += d[:n]
            s2 += d[n:]
        return np.concatenate([s1, s2])

    def simulate(self, q0, n_steps, t0=0.0):
        """Trajectory (N, n_steps+1)."""
        Q = np.empty((self.N, n_steps + 1))
        Q[:, 0] = q0
        t = t0
        for k in range(n_steps):
            Q[:, k + 1] = self.step(Q[:, k], t)
            t += self.dt
        return Q


class LiftedFHN:
    """Lifted coordinates z = [s1; s2_scale * s2; s1^2] / kappa.

    In these coordinates the FitzHugh-Nagumo dynamics are exactly quadratic.
    s2_scale balances the two fields in the POD and kappa makes z of order one.
    `step` advances z by one step of the wrapped solver, so a LiftedFHN can be
    handed directly to a correction.
    """

    def __init__(self, fom, s2_scale=5.0, kappa=1.0):
        self.fom, self.s2_scale, self.kappa = fom, s2_scale, kappa
        self.n = fom.nx

    def set_scale(self, Q):
        """Set kappa to the largest lifted snapshot norm of the trajectory Q."""
        self.kappa = 1.0
        Z = np.asfortranarray(self.encode(Q))         # one contiguous column per snapshot
        self.kappa = float(np.max(np.linalg.norm(Z, axis=0)))
        return self

    def encode(self, Q):
        """Physical [s1; s2] (columns) -> lifted, scaled, normalized z."""
        Q = np.atleast_2d(np.asarray(Q, dtype=float).T).T
        s1, s2 = Q[:self.n], Q[self.n:2 * self.n]
        Z = np.vstack([s1, self.s2_scale * s2, s1 * s1]) / self.kappa
        return Z.squeeze()

    def decode(self, Z):
        """Lifted z -> physical [s1; s2] (the lifted variable is dropped)."""
        Z = np.atleast_2d(np.asarray(Z, dtype=float).T).T * self.kappa
        Q = Z[:2 * self.n].copy()
        Q[self.n:] /= self.s2_scale
        return Q.squeeze()

    def step(self, z, t=0.0):
        return self.encode(self.fom.step(self.decode(z), t))
