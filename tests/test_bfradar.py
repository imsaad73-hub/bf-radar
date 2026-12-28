"""Quick checks that need no dataset: python -m pytest -q"""
import math, numpy as np
from bfradar.evidence import threshold, erlang_tail, low_sum, increment, benign_minutes
from bfradar.detector import certify_fpr, federated, predict
from bfradar.ledger import Ledger, pbft

def test_thresholds():
    assert math.isclose(threshold(1e-6, 1), math.log(1e6), rel_tol=1e-9)
    assert round(threshold(1e-6, 3), 2) == 19.13
    assert math.isclose(erlang_tail(threshold(1e-3, 5), 5), 1e-3, rel_tol=1e-6)
def test_f_colluders_cannot_raise_an_alert():
    assert low_sum([1e9, 0, 0, 0], 1) == 0
    assert low_sum([1e9, 1e9, 0, 0, 0, 0, 0], 2) == 0
def test_mean_likelihood_ratio_is_at_most_one():
    for p0 in (.02, .1, .3):
        for p in np.linspace(0, p0, 5): assert p * math.exp(increment(1, 1, p0)) + (1 - p) * math.exp(increment(0, 1, p0)) <= 1 + 1e-12
def test_false_alert_bound_holds():
    for bad in (0, 1):
        F = benign_minutes([.05] * 4, .05, [4.] * 4, 1., 60., 20000, 1, bad, np.random.default_rng(0))[3]
        assert (F >= threshold(1e-2, 3)).mean() <= 1e-2
def test_certificate_ignores_one_liar():
    rng = np.random.default_rng(0); flag = rng.random(8000) < .04; Y = np.zeros(8000); V = np.split(np.arange(8000), 4)
    p0 = certify_fpr(flag, Y, V, 1); assert .08 <= p0 <= .14
    lie = flag.copy(); lie[V[0]] = True; assert certify_fpr(lie, Y, V, 1) <= .14
def test_ledger_detects_tampering():
    L = Ledger(4); L.append([{"p": 1}], lambda h: [(i, L.sign(i, h.encode())) for i in range(3)]); assert L.verify()
    L.chain[1]["txs"][0]["p"] = 2; assert not L.verify()
def test_pbft_commits_with_a_crashed_primary():
    t, _ = pbft(np.full((4, 4), .02), np.random.default_rng(0), 0., 0, (0,)); assert np.isfinite(t[1:]).all() and t[1:].min() > 1
def test_poisoned_updates_are_rejected():
    rng = np.random.default_rng(0); X = rng.normal(size=(4000, 5)).astype(np.float32); y = (X[:, 0] > 0).astype(np.float32); parts = np.split(np.arange(4000), 4)
    P, acc, _ = federated(X, y, parts, 4, 1, rng, "gate", (0,), "flip"); assert not acc[-1, 0] and (predict(P, X) == (y > 0)).mean() > .9
