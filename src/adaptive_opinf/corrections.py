"""Correction sources: where the adaptive model gets new information from.

A correction is called every zs reduced steps and returns one full-order state.
Every correction has two methods:

    reset(q0, t0, dt, zs)        called at the start of a prediction
    __call__(k, q_prev, q_pred)  returns the correction state at step k, given the
                                 ROM state at step k-1 and its prediction at step k

A solver is anything with a method step(q, t) -> q_next (or such a function).
"""
import numpy as np


def _stepper(solver):
    return solver.step if hasattr(solver, "step") else solver


class Correction:
    calls = 0

    def reset(self, q0, t0, dt, zs):
        self.t0, self.dt, self.zs = t0, dt, zs
        self.calls = 0

    def __call__(self, k, q_prev, q_pred):
        raise NotImplementedError


class CoarseFOM(Correction):
    """Coarse-step FOM: its own trajectory, advanced by one step of size zs*dt
    per correction and never touched by the ROM.

    solver : a FOM whose step advances by zs*dt.
    """

    def __init__(self, solver):
        self.step = _stepper(solver)

    def reset(self, q0, t0, dt, zs):
        super().reset(q0, t0, dt, zs)
        self.q = np.array(q0, dtype=float, copy=True)

    def __call__(self, k, q_prev, q_pred):
        self.calls += 1
        self.q = self.step(self.q, self.t0 + (k - self.zs) * self.dt)
        return self.q.copy()


class ROMInitialized(Correction):
    """ROM-initialized FOM: one ordinary FOM step launched from the ROM state.

    solver : a FOM whose step advances by dt.
    """

    def __init__(self, solver):
        self.step = _stepper(solver)

    def __call__(self, k, q_prev, q_pred):
        self.calls += 1
        return self.step(q_prev.copy(), self.t0 + (k - 1) * self.dt)


class SensorCorrection(Correction):
    """Sparse, noisy sensor readings of the true system, fused with the ROM
    prediction. No full-order solve is involved.

    truth : the true trajectory (N, K+1); column k is read at step k.
    sensors : a SensorArray.
    noise : relative noise level sigma.
    beta : reconstruction weight (see calibrate_beta).
    seed : seed of the measurement noise.
    """

    def __init__(self, truth, sensors, noise=0.0, beta=0.0, seed=0):
        self.truth = truth
        self.sensors = sensors
        self.noise = noise
        self.beta = beta
        self.seed = seed

    def reset(self, q0, t0, dt, zs):
        super().reset(q0, t0, dt, zs)
        self.rng = np.random.default_rng(self.seed)
        if self.sensors.resample:
            self.sensors.reset()

    def __call__(self, k, q_prev, q_pred):
        self.calls += 1
        y = self.sensors.read(self.truth[:, k], self.noise, self.rng)
        return self.sensors.reconstruct(y, q_pred, self.beta)
