"""Every experiment of the paper. python experiments.py [workers] [replicates]; one row per replicate and configuration in results/*.csv"""
import os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json, time, multiprocessing as mp, numpy as np, pandas as pd
from bfradar.detector import *
from bfradar.network import Net, attack_event, DEF
from bfradar.ledger import crypto_cost
from bfradar.evidence import benign_minutes, threshold, erlang_tail, low_sum
DATA = {"CICIDS2017": load("data/CICIDS2017_sample.csv")[:2], "UNSW-NB15": load_unsw()[:2]}
REPS, ROUNDS, ATT = 30, 20, 30
SHARE = ("isolated", "fl_local", "central", "fl_direct", "fl_surge", "bfradar")

def prep(ds, seed, N=4, alpha=.3):
    rng = np.random.default_rng([77, seed, N, int(1000 * (alpha or 99)), len(ds)]); X, yc = DATA[ds]; i = subsample(yc, 60000, rng); X, yc = X[i], yc[i]
    tr, te = split(yc, rng); parts = partition(yc, tr, N, alpha, rng); mu, sd = scale_stats(X, parts); cut = [int(.9 * len(p)) for p in parts]
    return rng, yc, (yc != "BENIGN").astype(np.float32), te, parts, [p[:c] for p, c in zip(parts, cut)], [p[c:] for p, c in zip(parts, cut)], (X - mu) / sd

def rep(seed):
    print("start", seed, time.strftime("%H:%M:%S"), flush=True)
    out = {k: [] for k in ("detection", "network", "sensitivity", "poisoning", "falsealarm")}
    for ds, alphas in (("CICIDS2017", (None, 1.0, .3, .1)), ("UNSW-NB15", (.3,))):
        for alpha in alphas:
            rng, yc, Y, te, parts, tp, va, Z = prep(ds, seed, 4, alpha); T = Y[te] > 0; an = "IID" if alpha is None else str(alpha); ini = lambda: init(Z.shape[1], rng)
            ev = lambda F: scores(F[te], T, yc[te]); tag = dict(rep=seed, data=ds, alpha=an)
            fC = predict(train(ini(), Z[np.concatenate(tp)], Y[np.concatenate(tp)], ROUNDS, rng), Z); fI = [predict(train(ini(), Z[p], Y[p], ROUNDS, rng), Z) for p in tp]
            fed = lambda agg, **k: federated(Z, Y, parts, ROUNDS, 1, np.random.default_rng([seed, 5]), agg, **k)
            A = fed("avg")[0]; G, acc, _ = fed("gate"); FG, FA = predict(G, Z), predict(A, Z); si = [ev(F) for F in fI]
            out["detection"] += [dict(tag, scheme="central", **ev(fC)), dict(tag, scheme="fedavg", **ev(FA)), dict(tag, scheme="bfradar", kept=acc.mean(), **ev(FG)),
                                 dict(tag, scheme="isolated", worst=min(s["f1"] for s in si), **{k: np.mean([s[k] for s in si]) for k in si[0]})]
            if alpha != .3: continue
            cert = lambda F: certify_fpr(F, Y, va, 1); p0 = cert(FG); bad = (int(rng.integers(4)),); bent = {}
            for atk in ("flip", "scale", "adaptive"):
                for agg in ("avg", "median", "gate"):      # with four controllers the trimmed mean equals the median
                    P, ac, _ = federated(Z, Y, parts, ROUNDS, 1, np.random.default_rng([seed, 6]), agg, bad, atk); F = predict(P, Z)
                    out["poisoning"].append(dict(tag, attack=atk, agg=agg, kept_bad=ac[:, bad[0]].mean() if len(ac) else np.nan, kept_good=np.delete(ac, bad[0], 1).mean() if len(ac) else np.nan, **ev(F)))
                    if atk == "flip" and agg in ("avg", "gate"): bent[agg] = F
            ra, rb = te[yc[te] == "DoS"], te[yc[te] == "BENIGN"]; W = Net(4, np.random.default_rng([seed, 7]))
            use = {s: ([FG] * 4, [p0] * 4) for s in ("none", "fl_local", "fl_direct", "fl_surge", "bfradar")}
            use["central"] = ([fC] * 4, [certify_fpr(fC, Y, va, 0)] * 4); use["isolated"] = (fI, [certify_fpr(F, Y, [v], 0) for F, v in zip(fI, va)])
            def run(sch, dst, t2, flags=None, net=W, **kw):
                F, q = flags or use[sch]
                R = pd.DataFrame([r for r in (attack_event(net, sch, F, q, ra, rb, np.random.default_rng([seed, a, 8]), {**DEF, **kw}) for a in range(ATT)) if r])
                dst.append(dict(rep=seed, data=ds, scheme=sch, n=len(R), **t2, **R.mean().to_dict(), rec_med=R.recovery.median(), rec_p95=R.recovery.quantile(.95)))
            for samp in (.1, .01):                                         # main comparison: alarm rule x sharing rule
                for al in ("cusum", "window"):
                    for s in SHARE: run(s, out["network"], dict(samp=samp, alarm=al, variant=""), samp=samp, alarm=al)
                run("none", out["network"], dict(samp=samp, alarm="", variant=""), samp=samp)
            for v, kw in (("no_reroute", dict(reroute=False)), ("no_scrub", dict(scrub=False))): run("bfradar", out["network"], dict(samp=.1, alarm="cusum", variant=v), **kw)
            for g, F in bent.items(): run("bfradar", out["network"], dict(samp=.1, alarm="cusum", variant="poisoned_" + g), ([F] * 4, [cert(F)] * 4))
            fp = lambda F: float(F[rb].mean())                             # false alarms on benign traffic, with and without the certificate
            for mn, F in (("clean", FG), ("poisoned_avg", bent["avg"])):
                for rl, tot in (("steady", 20.), ("flash crowd", 500.)):
                    for pn, q in (("certified", cert(F)), ("fixed 0.02", .02)):
                        for m in (0, 1):
                            ml, mf, _, _ = benign_minutes([fp(F)] * 4, q, [tot * .1 / 4] * 4, .5, 60., 1000, 1, m, rng)
                            out["falsealarm"].append(dict(rep=seed, data=ds, model=mn, traffic=rl, p0rule=pn, p0=q, refused=float(q >= .4), fpr=fp(F), colluders=m,
                                local=float((ml[:, m:] >= threshold(1e-6, 1)).any(1).mean()), fused=float((mf >= threshold(1e-6, 3)).mean())))
            if ds != "CICIDS2017": continue
            S = out["sensitivity"]; w3 = ("fl_local", "fl_direct", "fl_surge", "bfradar")
            def sweep(par, vals, schemes, key=None, **fix):
                for v in vals:
                    for s, al in schemes: run(s, S, dict(param=par, value=float(np.mean(v)), alarm=al), alarm=al, **{**fix, (key or par): v})
            c = lambda *a: [(s, "cusum") for s in a]
            sweep("samp", (.003, .01, .03, .1, .3), c("central", *w3) + [("fl_surge", "window"), ("central", "window")])
            sweep("T", (.05, .1, .25, .5, 1.), c("bfradar") + [("fl_surge", "window")]); sweep("nsrc", (1, 3, 12, 48), c(*w3), samp=.01)
            sweep("inten", (1.1, 1.5, 2., 3., 5.), c("isolated", "central", "bfradar"), samp=.01); sweep("owd", ((5., 10.), (10., 40.), (50., 80.), (100., 150.)), c("fl_direct", "fl_surge", "bfradar"))
            sweep("B", (0., .1, .5, 1., 2.), c("fl_surge", "bfradar")); sweep("withhold", (0, 1), c(*w3), samp=.01); sweep("crash", (0, 1), c(*w3))
            for v in (0., .2, .3, .4, .5): run("bfradar", S, dict(param="evade", value=v, alarm="cusum"), evade=v); run("bfradar", S, dict(param="evade_noreroute", value=v, alarm="cusum"), evade=v, reroute=False)
    for N in (4, 7, 10, 13):
        if seed >= 20: break
        ds = "CICIDS2017"; rng, yc, Y, te, parts, tp, va, Z = prep(ds, seed, N); F = predict(federated(Z, Y, parts, ROUNDS, 1, rng, "gate")[0], Z); q = certify_fpr(F, Y, va, (N - 1) // 3)
        ra, rb = te[yc[te] == "DoS"], te[yc[te] == "BENIGN"]; W = Net(N, np.random.default_rng([seed, N, 7]), od=75 * N)
        for s in ("fl_local", "fl_direct", "fl_surge", "bfradar"):
            R = pd.DataFrame([r for r in (attack_event(W, s, [F] * N, [q] * N, ra, rb, np.random.default_rng([seed, a, N]), {**DEF, "samp": .01}) for a in range(ATT)) if r])
            out["sensitivity"].append(dict(rep=seed, data=ds, scheme=s, param="N", value=float(N), alarm="cusum", n=len(R), **R.mean().to_dict()))
    print("replicate", seed, "done", time.strftime("%H:%M:%S"), flush=True); return out

def bound_check():
    """Empirical exceedance of the fused statistic when every honest controller has exactly the certified rate, against the bound."""
    rng = np.random.default_rng(1); rows = []
    for N, f in ((4, 1), (7, 2), (13, 4)):
        for m in (0, f):
            for p0 in (.05, .18):
                _, _, S, F = benign_minutes([p0] * N, p0, [4.] * N, 1., 60., 200000, f, m, rng)
                for a in (1e-1, 1e-2, 1e-3, 1e-4): rows.append(dict(N=N, f=f, colluders=m, p0=p0, alpha=a, fused=float((F >= threshold(a, N - f)).mean()), local=float((S[:, -1] >= threshold(a, 1)).mean())))
    return pd.DataFrame(rows)

if __name__ == "__main__":
    t = time.time(); os.makedirs("results", exist_ok=True); n = int(sys.argv[2]) if len(sys.argv) > 2 else REPS
    with mp.get_context("fork").Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as p: R = p.map(rep, range(n), chunksize=1)
    for k in R[0]: pd.DataFrame([r for q in R for r in q[k]]).to_csv(f"results/{k}.csv", index=False)
    bound_check().to_csv("results/bound.csv", index=False); a, b = crypto_cost()
    json.dump(dict(minutes=(time.time() - t) / 60, sign_ms=1e3 * a, verify_ms=1e3 * b, replicates=n, data={k: dict(records=len(y), features=int(X.shape[1]),
        params=int(sum(q.size for q in init(X.shape[1], np.random.default_rng(0)))), classes={c: int(v) for c, v in zip(*np.unique(y, return_counts=True))}) for k, (X, y) in DATA.items()}), open("results/meta.json", "w"), indent=1)
