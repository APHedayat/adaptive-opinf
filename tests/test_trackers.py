import numpy as np
import pytest

from adaptive_opinf import GROUSE, ISVD, PAST, Direct, OneStep, Oja, WindowedSVD, pod_basis

TRACKERS = [ISVD(0.5), Oja(0.1), OneStep(), GROUSE(0.1), PAST(0.95), PAST(0.95, least_squares=True),
            WindowedSVD(8), Direct(8)]


@pytest.mark.parametrize("tracker", TRACKERS, ids=lambda t: type(t).__name__)
def test_trackers_keep_an_orthonormal_basis_of_rank_r(tracker):
    rng = np.random.default_rng(0)
    snaps = rng.standard_normal((50, 10))
    Phi, S = pod_basis(snaps, 4)
    tracker.start(Phi, S, snaps)
    for _ in range(5):
        q = rng.standard_normal(50)
        Phi = tracker.update(Phi, q, Phi.T @ q)
    assert Phi.shape == (50, 4)
    assert np.allclose(Phi.T @ Phi, np.eye(4), atol=1e-6)


def test_isvd_picks_up_a_new_direction():
    rng = np.random.default_rng(1)
    snaps = rng.standard_normal((30, 6))
    Phi, S = pod_basis(snaps, 3)
    tracker = ISVD(forgetting=0.0)                    # forget everything
    tracker.start(Phi, S, snaps)
    q = rng.standard_normal(30)
    Phi = tracker.update(Phi, q, None)
    assert np.isclose(np.linalg.norm(Phi @ (Phi.T @ q)), np.linalg.norm(q))
