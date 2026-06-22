import numpy as np

from eeg_snn_ftj_soi.snn import STDP, STDPParameters


def test_pre_before_post_potentiates_weight() -> None:
    rule = STDP(1, 1, STDPParameters(eta=0.1, A_up=1.0, A_down=-1.0))
    weights = np.array([[0.5]])
    rule.update(weights, np.array([1]), np.array([0]))
    rule.update(weights, np.array([0]), np.array([1]))
    assert weights[0, 0] > 0.5


def test_post_before_pre_depresses_weight() -> None:
    rule = STDP(1, 1, STDPParameters(eta=0.1, A_up=1.0, A_down=-1.0))
    weights = np.array([[0.5]])
    rule.update(weights, np.array([0]), np.array([1]))
    rule.update(weights, np.array([1]), np.array([0]))
    assert weights[0, 0] < 0.5

