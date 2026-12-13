import numpy as np
from scripts.statistical_analysis import ap_evaluator, holm, contrasts
from src.evaluation.metrics import ap


def test_bootstrap_multiplicities_ties_and_correction():
    y = np.tile(np.eye(4), (4, 1))
    p = np.random.default_rng(42).integers(0, 4, size=y.shape).astype(float)
    groups = np.arange(len(y))//4
    counts = np.array([0, 3, 1, 0])
    repeat = np.repeat(np.arange(len(y)), counts[groups])
    np.testing.assert_allclose(ap_evaluator(y, p, groups)(counts), ap(y[repeat], p[repeat]))
    np.testing.assert_allclose(holm([.04, .01, .03]), [.06, .03, .06])
    np.testing.assert_allclose(contrasts({"B7": np.array([1, 1, 0, 0]),
                                          "B3": np.ones(4), "B10": np.ones(4)}), [-1, 1])
