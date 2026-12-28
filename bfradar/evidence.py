"""Sequential evidence. Local CUSUM of flagged/unflagged records and Byzantine-tolerant fusion.

The fusion statistic is the Low-Sum-CUSUM of Fellouris, Bayraktar and Lai (IEEE Trans. Inf. Theory, 2018): the sum of the
N - f smallest local statistics. New here: Bernoulli evidence from a learned detector whose false-positive rate is only known
through a quorum certificate, evidence restricted to flows that enter at the reporting domain, and evaluation by ledger replicas."""
import math, numpy as np
P1, ALPHA = .5, 1e-6
def increment(h, m, p0, p1=P1): return h * math.log(p1 / p0) + (m - h) * math.log((1 - p1) / (1 - p0))
def erlang_tail(a, n): return math.exp(-a) * sum(a ** j / math.factorial(j) for j in range(n))
def threshold(alpha, n):
    """Smallest a with P(sum of n unit exponentials >= a) <= alpha; n = 1 gives log(1/alpha)."""
    lo, hi = 0., 200.
    for _ in range(80):
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if erlang_tail(mid, n) > alpha else (lo, mid)
    return hi
def low_sum(E, f): return float(np.sort(np.asarray(E, float))[: len(E) - f].sum())

def benign_minutes(p, p0, rates, T, H, runs, f, bad, rng, surge=None, p1=P1):
    """Simulates `runs` benign periods of H seconds. p: true false-positive rate per controller; rates: sampled benign records/s
    per controller; bad: number of colluders reporting unlimited evidence. Returns the per-poll maxima over time of the local
    statistics and of the fused statistic, and the statistics at the final poll."""
    N = len(rates); S = np.zeros((runs, N)); a, b = math.log(p1 / p0), math.log((1 - p1) / (1 - p0)); ml = np.zeros((runs, N)); mf = np.zeros(runs)
    for _ in range(int(round(H / T))):
        m = rng.poisson(np.asarray(rates) * T, (runs, N)); h = rng.binomial(m, p); S = np.maximum(0, S + h * a + (m - h) * b)
        E = S.copy(); E[:, :bad] = 1e9; F = np.sort(E, 1)[:, : N - f].sum(1); ml = np.maximum(ml, S); mf = np.maximum(mf, F)
    return ml, mf, S, F
