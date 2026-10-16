import numpy as np

from adaptive_opinf.features import ckron, feature_dim, feature_map, features


def test_ckron_order():
    a = np.array([1.0, 2.0, 3.0])
    # (i, j) with i >= j, row by row
    assert np.allclose(ckron(a), [1, 2, 4, 3, 6, 9])


def test_feature_map_matches_transformed_features():
    rng = np.random.default_rng(0)
    r, m = 4, 2
    T = rng.standard_normal((r, r))
    a, u = rng.standard_normal(r), rng.standard_normal(m)
    for quadratic in (False, True):
        H = feature_map(T, quadratic, m)
        assert H.shape == (feature_dim(r, quadratic, m),) * 2
        assert np.allclose(features(T @ a, quadratic, u), H @ features(a, quadratic, u))
