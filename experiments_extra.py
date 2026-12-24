"""Two additional experiments. python experiments_extra.py [workers] [replicates]
1. window.csv: is the window rule merely badly tuned? Window length and record threshold are swept with surge endorsement and direct alerts.
2. forged.csv: one compromised controller claims an attack on a prefix that receives only benign traffic, with flash crowds of different size."""
import os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import time, math, multiprocessing as mp, numpy as np, pandas as pd
from experiments import prep, ROUNDS, ATT, REPS
from bfradar.detector import *
from bfradar.network import Net, attack_event, DEF
from bfradar.evidence import threshold, increment, P1

def benign(rates, p, p0, H, T, runs, rng, win):
    """Benign records per controller and poll: exceedance of the sequential statistics, and of window rules given as (length, k_min)."""
    K = int(round(H / T)); N = len(rates); S = np.zeros((runs, N)); up, dn = math.log(P1 / p0), math.log((1 - P1) / (1 - p0)); loc = np.zeros(runs, bool); fus = np.zeros(runs, bool); lie = np.zeros(runs, bool)
    A1, A3 = threshold(1e-6, 1), threshold(1e-6, N - 1); hs = np.zeros((K, runs, N), np.int32); ms = np.zeros_like(hs)
    for t in range(K):
        m = rng.poisson(rates * T, (runs, N)); h = rng.binomial(m, p); hs[t], ms[t] = h, m; S = np.maximum(0, S + h * up + (m - h) * dn)
        loc |= (S >= A1).any(1); q = np.sort(S, 1); fus |= q[:, :-1].sum(1) >= A3
        E = S.copy(); E[:, 0] = np.inf; lie |= np.sort(E, 1)[:, :-1].sum(1) >= A3
    ch, cm = np.concatenate([np.zeros((1, runs, N), int), hs.cumsum(0)]), np.concatenate([np.zeros((1, runs, N), int), ms.cumsum(0)]); w = {}
    for L, k in win:
        l = int(round(L / T)); i = np.arange(1, K + 1); j = np.maximum(i - l, 0); hh, mm = ch[i] - ch[j], cm[i] - cm[j]; w[L, k] = float(((hh >= k) & (hh >= .5 * mm)).any((0, 2)).mean())
    return loc.mean(), fus.mean(), lie.mean(), w
WIN = [(L, k) for L in (.5, 1., 2., 5., 10.) for k in (5, 10)]
def rep(seed):
    o1, o2 = [], []
    for ds in ("CICIDS2017", "UNSW-NB15"):
        rng, yc, Y, te, parts, tp, va, Z = prep(ds, seed, 4, .3); FG = predict(federated(Z, Y, parts, ROUNDS, 1, np.random.default_rng([seed, 5]), "gate")[0], Z); p0 = certify_fpr(FG, Y, va, 1)
        ra, rb = te[yc[te] == "DoS"], te[yc[te] == "BENIGN"]; W = Net(4, np.random.default_rng([seed, 7])); fpr = float(FG[rb].mean()); r2 = np.random.default_rng([seed, 9])
        for samp in (.01, .1):
            fa = {R: benign(np.full(4, R * samp / 4), fpr, p0, 60., .1, 500, r2, WIN)[3] for R in (20., 520.)}
            for L, k in WIN:
                for s in ("fl_direct", "fl_surge"):
                    Q = pd.DataFrame([r for r in (attack_event(W, s, [FG] * 4, [p0] * 4, ra, rb, np.random.default_rng([seed, a, 8]), {**DEF, "samp": samp, "alarm": "window", "win": L, "kmin": k}) for a in range(ATT)) if r])
                    o1.append(dict(rep=seed, data=ds, samp=samp, win=L, kmin=k, scheme=s, false_steady=fa[20.][L, k], false_crowd=fa[520.][L, k], **Q.mean().to_dict()))
        for R in (0, 20, 50, 100, 200, 500, 2000):         # crowd size in flows/s, on top of 20 flows/s
            sur = []; fu = []
            for _ in range(20):
                tgt = int(r2.integers(120)); src = r2.integers(120, size=12); share = r2.dirichlet(np.ones(12) * 2); see = np.zeros(4); ing = np.zeros(4)
                for s, x in zip(src, share):
                    path = W.route(s, tgt, W.prop) if s != tgt else []; ing[s // 30] += x
                    for d in {W.edges[e][0] // 30 for e in path} | {tgt // 30}: see[d] += x
                liar = int(r2.integers(4)); sur.append(any(see[j] * R + 20 >= 40 for j in range(4) if j != liar)); o = [liar] + [j for j in range(4) if j != liar]
                fu.append(benign((ing[o] * R + 5) * .1, fpr, p0, 60., .1, 50, r2, [])[2])
            o2.append(dict(rep=seed, data=ds, crowd=R, direct=1., surge=np.mean(sur), fused=np.mean(fu), fpr=fpr, p0=p0))
    print("replicate", seed, "done", time.strftime("%H:%M:%S"), flush=True); return o1, o2
if __name__ == "__main__":
    n = int(sys.argv[2]) if len(sys.argv) > 2 else REPS
    with mp.get_context("fork").Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as p: R = p.map(rep, range(n), chunksize=1)
    tag = "" if n == REPS else ".trial"
    for i, k in enumerate(("window", "forged")): pd.DataFrame([r for q in R for r in q[i]]).to_csv(f"results/{k}{tag}.csv", index=False)
