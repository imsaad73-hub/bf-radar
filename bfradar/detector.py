"""Data preparation, NumPy MLP and the federated training schemes."""
import numpy as np, pandas as pd

def load(path):
    d = pd.read_csv(path).replace([np.inf, -np.inf], np.nan).dropna()
    d = d.drop_duplicates()                       # remove exact duplicates BEFORE splitting (no leakage)
    y = d.pop("Label").to_numpy()
    d = d.loc[:, d.nunique() > 1]                 # constant columns carry no information
    X = d.to_numpy(np.float64)
    X = np.sign(X) * np.log1p(np.abs(X))          # compress heavy tails
    return X.astype(np.float32), y, list(d.columns)

def load_unsw(folder="data"):
    """UNSW-NB15: both published partitions, identifiers and duplicates removed; categories become indicator columns."""
    d = pd.concat([pd.read_csv(f"{folder}/UNSW_NB15_{p}-set.csv", encoding="utf-8-sig") for p in ("training", "testing")])
    d = d.drop(columns=["id", "label"]).drop_duplicates(); y = d.pop("attack_cat").str.strip().replace({"Normal": "BENIGN", "Backdoors": "Backdoor"}).to_numpy()
    top = d.proto.value_counts().index[:8]; d["proto"] = d.proto.where(d.proto.isin(top), "other")
    C = pd.get_dummies(d[["proto", "service", "state"]].astype(str)).to_numpy(np.float32); d = d.drop(columns=["proto", "service", "state"])
    X = d.to_numpy(np.float64); X = np.sign(X) * np.log1p(np.abs(X))
    return np.hstack([X.astype(np.float32), C]), y, list(d.columns)

def subsample(y, n, rng):
    """Stratified subsample of n records."""
    if len(y) <= n: return np.arange(len(y))
    return np.sort(np.concatenate([rng.choice(np.where(y == c)[0], max(20, round(n * (y == c).mean())), replace=False) for c in np.unique(y)]))

def certify_fpr(flag, Yb, val, f, floor=.02, cap=.4):
    """False-positive certificate: every controller reports a 95% upper bound (Wilson) of the rate on its own held-out benign
    flows; the (f+1)-th largest report, doubled, becomes p0. At most f Byzantine reports cannot set it outside the honest range."""
    U = []
    for v in val:
        b = v[Yb[v] == 0]; n = max(len(b), 1); p = flag[b].mean() if len(b) else 1.; z = 1.645
        U.append((p + z * z / 2 / n + z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n)) / (1 + z * z / n))
    return float(np.clip(2 * np.sort(U)[::-1][min(f, len(U) - 1)], floor, cap))

def split(y, rng, test=0.3):
    te = np.zeros(len(y), bool)
    for c in np.unique(y):
        i = rng.permutation(np.where(y == c)[0]); te[i[:int(round(test * len(i)))]] = True
    return np.where(~te)[0], np.where(te)[0]

def partition(y, idx, N, alpha, rng):
    """Benign flows are shared evenly; every attack class is spread by a Dirichlet(alpha) draw."""
    parts = [[] for _ in range(N)]
    for c in np.unique(y[idx]):
        i = rng.permutation(idx[y[idx] == c])
        p = np.full(N, 1 / N) if (c == "BENIGN" or alpha is None) else rng.dirichlet(np.full(N, alpha))
        for k, s in enumerate(np.split(i, (np.cumsum(p)[:-1] * len(i)).astype(int))): parts[k].append(s)
    return [rng.permutation(np.concatenate(p)) for p in parts]

LAYERS = (128, 64, 32, 1)
def init(d, rng):
    P, a = [], d
    for b in LAYERS:
        P += [(rng.normal(0, np.sqrt(2 / a), (a, b))).astype(np.float32), np.zeros(b, np.float32)]; a = b
    return P
def flat(P): return np.concatenate([p.ravel() for p in P])
def unflat(v, P):
    o, i = [], 0
    for p in P: o.append(v[i:i + p.size].reshape(p.shape).astype(np.float32)); i += p.size
    return o
def forward(P, X, keep=False):
    A = [X]
    for l in range(0, len(P), 2):
        Z = A[-1] @ P[l] + P[l + 1]
        A.append(np.maximum(Z, 0) if l < len(P) - 2 else Z)
    return A if keep else A[-1][:, 0]
def predict(P, X): return forward(P, X) > 0
def loss(P, X, y):
    z = forward(P, X); return float(np.mean(np.logaddexp(0, z) - y * z))

def train(P, X, y, epochs, rng, lr=1e-3, bs=128):
    """Adam with binary cross-entropy; returns new parameters."""
    P = [p.copy() for p in P]; m = [np.zeros_like(p) for p in P]; v = [np.zeros_like(p) for p in P]; t = 0
    for _ in range(epochs):
        o = rng.permutation(len(y))
        for s in range(0, len(o), bs):
            b = o[s:s + bs]; A = forward(P, X[b], True)
            g = ((1 / (1 + np.exp(-np.clip(A[-1][:, 0], -30, 30))) - y[b]) / len(b)).astype(np.float32)[:, None]
            G = [None] * len(P)
            for l in range(len(P) - 2, -1, -2):
                G[l] = A[l // 2].T @ g; G[l + 1] = g.sum(0)
                if l: g = (g @ P[l].T) * (A[l // 2] > 0)
            t += 1; c = lr * np.sqrt(1 - .999 ** t) / (1 - .9 ** t)
            for i in range(len(P)):
                m[i] = .9 * m[i] + .1 * G[i]; v[i] = .999 * v[i] + .001 * G[i] ** 2
                P[i] -= c * m[i] / (np.sqrt(v[i]) + 1e-8)
    return P

def scale_stats(X, parts):
    """Global mean/std from per-domain counts, sums and squared sums only (no raw records leave a domain)."""
    n = sum(len(p) for p in parts)
    s = sum(X[p].sum(0, dtype=np.float64) for p in parts); q = sum((X[p].astype(np.float64) ** 2).sum(0) for p in parts)
    mu = s / n; return mu.astype(np.float32), np.sqrt(np.maximum(q / n - mu ** 2, 1e-6)).astype(np.float32)

def federated(X, y, parts, rounds, epochs, rng, agg="gate", bad=(), attack=None, tau=2.0, log=None):
    """agg: 'avg' FedAvg | 'median' | 'trim' | 'gate' quorum-validated FedAvg (BF-RADAR)."""
    N = len(parts); f = (N - 1) // 3
    tr = [p[: int(.9 * len(p))] for p in parts]; va = [p[int(.9 * len(p)):] for p in parts]
    G = init(X.shape[1], rng); acc = []; hist = []
    for r in range(rounds):
        D = []
        for k in range(N):
            yk = 1 - y[tr[k]] if (k in bad and attack == "flip") else y[tr[k]]
            d = flat(train(G, X[tr[k]], yk, epochs, rng)) - flat(G)
            if k in bad and attack == "scale": d = -3.0 * d
            if k in bad and attack == "flip": d = 3.0 * d
            if k in bad and attack == "adaptive":          # largest reversed step that still passes the rule on the attacker's own flows
                ref = loss(unflat(flat(G) + d, G), X[va[k]], y[va[k]]); g = flat(G)
                for c in (3., 2., 1., .5, .25, .1, .05):
                    if loss(unflat(g - c * d, G), X[va[k]], y[va[k]]) <= tau * ref + .05: break
                d = -c * d
            D.append(d)
        D = np.stack(D); w = np.array([len(t) for t in tr], float); g0 = flat(G)
        use = np.ones(N, bool)
        if agg == "gate":                          # each controller scores every update on its own held-out flows
            L = np.array([[loss(unflat(g0 + D[i], G), X[va[j]], y[va[j]]) for i in range(N)] for j in range(N)])
            L = np.nan_to_num(L, nan=1e9, posinf=1e9)
            R = L > tau * np.median(L, 1, keepdims=True) + 0.05
            for j in bad: R[j] = True; R[j, list(bad)] = False   # Byzantine voters reject honest work
            use = R.sum(0) <= f                    # f Byzantine votes alone can never exclude an update
            acc.append(use)
        if agg == "median": step = np.median(D, 0)
        elif agg == "trim": step = np.sort(D, 0)[f:N - f].mean(0)
        else: step = (w[use, None] * D[use]).sum(0) / w[use].sum() if use.any() else np.zeros_like(g0)
        G = unflat(g0 + step, G)
        if log is not None: hist.append(log(G))
    return G, np.array(acc), hist

def scores(p, t, cls):
    tp = (p & t).sum(); fp = (p & ~t).sum(); fn = (~p & t).sum()
    pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
    out = dict(precision=pr, recall=rc, f1=2 * pr * rc / max(pr + rc, 1e-9), fpr=fp / max((~t).sum(), 1))
    rec = {c: p[cls == c].mean() for c in np.unique(cls) if c != "BENIGN"}
    out["macro_recall"] = float(np.mean(list(rec.values()))); out.update({"r_" + c: v for c, v in rec.items()})
    return {k: float(v) for k, v in out.items()}
