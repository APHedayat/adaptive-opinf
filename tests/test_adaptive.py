import numpy as np
import pytest

import adaptive_opinf as ao
from adaptive_opinf.problems import Burgers


@pytest.fixture(scope="module")
def burgers():
    fom = Burgers(N=200, dt=1e-3)
    return fom, fom.simulate(fom.initial_condition(), 100)


def _model(correction, **kw):
    return ao.AdaptiveOpInf(r=4, correction=correction, model=ao.OpInfModel(reg=1e-6), zs=5, dt=1e-3, **kw)


def test_one_correction_every_zs_steps(burgers):
    fom, Q = burgers
    for corr in (ao.CoarseFOM(Burgers(N=200, dt=5e-3)), ao.ROMInitialized(Burgers(N=200, dt=1e-3))):
        rom = _model(corr).fit(Q[:, :10])
        Qr = rom.predict(Q[:, 0], 100)
        assert Qr.shape == Q.shape
        assert rom.n_corrections == 100 // 5


def test_without_corrections_it_is_static_opinf(burgers):
    fom, Q = burgers
    rom = _model(ao.ROMInitialized(fom), start=np.inf).fit(Q[:, :10])
    static = ao.StaticOpInf(4, ao.OpInfModel(reg=1e-6)).fit(Q[:, :10])
    assert np.allclose(rom.predict(Q[:, 0], 100), static.predict(Q[:, 0], 100))
    assert rom.n_corrections == 0


@pytest.mark.parametrize("update", [ao.RLS("oblique", True), ao.RLS("orthogonal", False, ridge=1e-6),
                                    ao.TransportOnly(), ao.Refit(8), ao.TransportRefit(8)],
                         ids=lambda u: type(u).__name__)
def test_every_operator_update_runs(burgers, update):
    fom, Q = burgers
    rom = _model(ao.CoarseFOM(Burgers(N=200, dt=5e-3)), operator_update=update).fit(Q[:, :10])
    assert np.all(np.isfinite(rom.predict(Q[:, 0], 100)))


def test_adaptation_beats_static_on_burgers(burgers):
    fom, Q = burgers
    rom = _model(ao.CoarseFOM(Burgers(N=200, dt=5e-3)), tracker=ao.ISVD(0.01),
                 operator_update=ao.RLS(forgetting=0.8, delta=1e-2)).fit(Q[:, :10])
    static = ao.StaticOpInf(4, ao.OpInfModel(reg=1e-6)).fit(Q[:, :10])
    assert ao.relative_error(rom.predict(Q[:, 0], 100), Q) < ao.relative_error(static.predict(Q[:, 0], 100), Q)


def test_sensor_correction(burgers):
    fom, Q = burgers
    lap = ao.periodic_laplacian(200, 1, fom.dx, 1.0)
    for resample in (False, True):
        sensors = ao.SensorArray(200, 50, lap, resample=resample, seed=0)
        beta = ao.calibrate_beta(sensors, Q[:, :10], noise=0.01)
        rom = _model(ao.SensorCorrection(Q, sensors, noise=0.01, beta=beta)).fit(Q[:, :10])
        assert np.all(np.isfinite(rom.predict(Q[:, 0], 100)))
        assert rom.n_corrections == 20
