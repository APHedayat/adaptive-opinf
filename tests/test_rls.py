import numpy as np
import pytest

from adaptive_opinf import OpInfModel, RLS
from adaptive_opinf.features import features


def _run(projection, sqrt, ridge=None, seed=0):
    rng = np.random.default_rng(seed)
    r = 3
    model = OpInfModel()
    model.O = rng.standard_normal((r, 1 + r))
    rls = RLS(projection, sqrt=sqrt, forgetting=0.95, delta=0.5, ridge=ridge)
    rls.start(model, [])
    for _ in range(10):
        Q, _ = np.linalg.qr(np.eye(r) + 0.05 * rng.standard_normal((r, r)))
        a_prev, a_next = rng.standard_normal(r), rng.standard_normal(r)
        rls.update(model, Q, [(a_prev, a_next, None)], [], None)
    return model.O, rls.memory


@pytest.mark.parametrize("projection", ["operator", "data"])
def test_direct_and_square_root_agree(projection):
    O1, P1 = _run(projection, sqrt=False)
    O2, P2 = _run(projection, sqrt=True)
    assert np.allclose(O1, O2) and np.allclose(P1, P2)


@pytest.mark.parametrize("sqrt", [False, True])
def test_ridge_shrinks_the_prediction(sqrt):
    O0, _ = _run("operator", sqrt)
    O1, P = _run("operator", sqrt, ridge=1e-2)
    assert np.allclose(O1, O0 @ np.linalg.inv(np.eye(P.shape[0]) + 1e-2 * P))


def test_rls_without_forgetting_matches_least_squares():
    rng = np.random.default_rng(1)
    r, k = 2, 40
    O_true = rng.standard_normal((r, 1 + r))
    model = OpInfModel()
    model.O = np.zeros((r, 1 + r))
    rls = RLS(forgetting=1.0, delta=1e8)
    rls.start(model, [])
    A = rng.standard_normal((r, k))
    for j in range(k):
        f = features(A[:, j])
        rls.update(model, np.eye(r), [(A[:, j], O_true @ f, None)], [], None)
    assert np.allclose(model.O, O_true, atol=1e-6)
