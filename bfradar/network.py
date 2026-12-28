"""Flow-level multi-domain SD-WAN model: topology, demands, link state, rerouting and attack containment."""
import heapq, numpy as np
from .ledger import pbft
from .evidence import increment, threshold, low_sum, ALPHA

class Net:
    def __init__(self, N, rng, n=30, gw=3, od=300, inter=.35):
        self.N, self.n = N, n; V = N * n; E = {}
        def add(a, b, d):
            if (a, b) not in E: E[(a, b)] = d; E[(b, a)] = d
        for k in range(N):                                     # ring plus random chords inside each domain
            o = k * n; pr = rng.permutation(n)
            for i in range(n): add(o + pr[i], o + pr[(i + 1) % n], rng.uniform(1, 5))
            for i in range(n):
                for j in range(i + 2, n):
                    if rng.random() < .08: add(o + i, o + j, rng.uniform(1, 8))
        for a in range(N):                                     # two inter-domain links per domain pair
            for b in range(a + 1, N):
                for _ in range(2): add(a * n + rng.integers(gw), b * n + rng.integers(gw), rng.uniform(5, 30))
        self.edges = list(E); self.eid = {e: i for i, e in enumerate(self.edges)}
        self.prop = np.array([E[e] for e in self.edges]); self.adj = [[] for _ in range(V)]
        for i, (a, b) in enumerate(self.edges): self.adj[a].append((b, i))
        self.edom = np.array([a // n for a, b in self.edges])  # controller that meters the link (sending side)
        S = rng.integers(V, size=od); T = np.empty(od, int)
        for i in range(od):
            while True:
                T[i] = rng.integers(V) if rng.random() < inter else S[i] // n * n + rng.integers(n)
                if T[i] != S[i]: break
        self.S, self.T = S, T; self.vol = np.minimum(rng.pareto(1.5, od) + 1, 20) * 10.0     # Mbit/s
        self.path = [self.route(s, t, self.prop) for s, t in zip(S, T)]
        self.M = np.zeros((od, len(self.edges)))
        for i, p in enumerate(self.path): self.M[i, p] = 1
        load = self.vol @ self.M; self.cap = np.maximum(load / rng.uniform(.25, .6, len(load)), 200.0)
        self.base_lat = self.quality(load)[1] @ self.M.T
    def route(self, s, t, cost):
        D = {s: 0.0}; prev = {}; h = [(0.0, s)]; done = set()
        while h:
            d, u = heapq.heappop(h)
            if u == t: break
            if u in done: continue
            done.add(u)
            for v, i in self.adj[u]:
                x = d + cost[i]
                if x < D.get(v, np.inf): D[v] = x; prev[v] = (u, i); heapq.heappush(h, (x, v))
        if t not in prev or not np.isfinite(D[t]): return None
        o = []; u = t
        while u != s: u, i = prev[u]; o.append(i)
        return o[::-1]
    def quality(self, load):
        rho = load / self.cap; r = np.minimum(rho, .99)
        q = np.where(rho >= 1, 50.0, np.minimum(50.0, .5 * r / (1 - r)))      # queueing delay, 50 ms buffer
        return np.where(rho > 1, 1 - 1 / np.maximum(rho, 1e-9), 0.0), self.prop + q

DEF = dict(T=.1, samp=.1, alarm="cusum", kmin=10, frac=.5, win=.5, rate=500., inten=1.5, H=60., B=.1, owd=(10., 40.), crash=0, withhold=0, surge=2.0, evade=0.0,
           w=(1.0, 50.0, 10.0), reroute=True, scrub=True, nsrc=None, benign=20.0, alpha=ALPHA)

def attack_event(net, scheme, flagged, p0, rec_att, rec_ben, rng, P=DEF, crypto=(2e-4, 2e-4)):
    """One volumetric attack on one prefix.
    scheme: none | isolated | central | fl_local | fl_direct | fl_surge | bfradar
    flagged[d][r]: detector of controller d flags test record r; p0[d]: certified false-positive rate used by controller d."""
    N, n = net.N, net.n; f = (N - 1) // 3; H = P["H"]
    tgt = int(rng.integers(N * n)); vd = tgt // n; k = N * 3 if P["nsrc"] is None else P["nsrc"]
    src = rng.integers(N * n, size=k); src = np.where(src == tgt, (src + 1) % (N * n), src)
    share = rng.dirichlet(np.ones(k) * 2); paths = [net.route(s, tgt, net.prop) for s in src]
    MA = np.zeros((k, len(net.edges)))
    for i, p in enumerate(paths): MA[i, p] = 1
    doms = [list(dict.fromkeys([net.edges[e][0] // n for e in p] + [vd])) for p in paths]
    foot = share @ MA; last = foot > .15; V = P["inten"] * np.min(net.cap[last] / foot[last])
    m = 200; R = rng.choice(rec_att, (k, m)); slip = rng.random((k, m)) < P["evade"]; RB = rng.choice(rec_ben, 400)
    fl = [[flagged[d][R[i]] & ~slip[i] for i in range(k)] for d in range(N)]; fb = np.array([flagged[d][RB].mean() for d in range(N)])
    owd = rng.uniform(*P["owd"], (N, N)) / 1e3; owd = (owd + owd.T) / 2; np.fill_diagonal(owd, 0); c_owd = rng.uniform(*P["owd"], N) / 1e3
    phase = rng.uniform(0, P["T"], N); order = [d for d in rng.permutation(N) if d != vd]; crashed = set(order[: P["crash"]]); mute = set(order[: P["withhold"]])
    prim = int(rng.integers(N)); to_t = net.T == tgt; inst = lambda: rng.uniform(.05, .15)
    enf = np.full(N, np.inf); alarm = np.full(N, np.inf); know = np.zeros((N, N), bool); shared = np.nan; proposed = False; msgs = 0; Q = []; seq = 0
    AL, AF = threshold(P["alpha"], 1), threshold(P["alpha"], N - f); S = np.zeros(N); G = np.zeros(N); Ev = np.zeros(N); Rep = np.zeros(N); Sc = 0.; W = [[] for _ in range(N)]; Wc = []
    def push(t, *a):
        nonlocal seq; seq += 1; heapq.heappush(Q, (t, seq) + a)
    for d in range(N): push(phase[d] + 1e-9, "poll", d)
    M = net.M.copy(); cache = {}
    def attack(t):
        """Attack load per link and, per controller, the arriving and flagged attack shares (all flows / flows entering there)."""
        key = tuple(enf <= t)
        if key in cache: return cache[key]
        load = np.zeros(len(net.edges)); seen = np.zeros((4, N))
        for i in range(k):
            a = np.ones(m, bool); fr = {}
            for j, d in enumerate(doms[i]):
                x, y = a.mean() * share[i], (a & fl[d][i]).mean() * share[i]; seen[0, d] += x; seen[1, d] += y
                if j == 0: seen[2, d] += x; seen[3, d] += y
                if key[d]: a = a & ~fl[d][i]
                fr[d] = a.mean()
            for e in paths[i]: load[e] += V * share[i] * fr[net.edom[e]]
        cache[key] = (load, seen); return cache[key]
    def state(t):
        la, _ = attack(t); tot = la + net.vol @ M; loss, lat = net.quality(tot)
        Z = M @ np.stack([np.log(np.maximum(1 - loss, 1e-9)), lat], 1); D = Z[:, 1]; ok = (Z[:, 0] >= np.log(.99)) & (D <= net.base_lat + 30.0)
        on = enf <= t; w = np.where(to_t, 1 - fb[on].mean(), 1.0) if on.any() else np.ones(len(ok)); return ok, w, D, tot
    ok, okw, D, _ = state(0); hist = [(0.0, ok, okw, D)]; hit = ~ok; reroutes = 0
    if not hit.any(): return None                              # the attack violates no SLA
    def react(d, t):
        """Controller d moves its own SLA-violating aggregates, using only link states it knows."""
        nonlocal reroutes; ok0, _, _, load = state(t); load = load.copy(); vis = know[d][net.edom] | (net.edom == d); a, b, g = P["w"]
        risk = np.where(vis & (load / net.cap > .95), 1.0, 0.0)
        for i in np.where(~ok0 & (net.S // n == d))[0]:
            old = np.where(M[i] > 0)[0]; load[old] -= net.vol[i]; r = np.where(vis, load / net.cap, .4)
            cost = a * net.prop + b * risk + g * r + np.where(vis & (load + net.vol[i] > .95 * net.cap), 1e6, 0)
            p = net.route(net.S[i], net.T[i], cost)
            if p is not None and sum(cost[p]) < 1e6 and set(p) != set(old): M[i] = 0; M[i, p] = 1; reroutes += 1; old = np.array(p)
            load[old] += net.vol[i]
    def learn(d, t, who):
        if d in crashed: return
        know[d][list(who)] = True; x = t + inst()
        if not np.isfinite(enf[d]): push(x, "enforce", d)
        push(x + .02, "reroute", d)                            # scrub first, then move what still violates the SLA
    def commit(t, start):
        nonlocal shared, msgs, proposed
        proposed = True; cm, mm = pbft(owd, rng, t + rng.uniform(0, P["B"]), prim, tuple(crashed), sum(crypto)); msgs += mm; shared = float(np.median(cm[np.isfinite(cm)])) - start
        for j in range(N):
            if np.isfinite(cm[j]): push(cm[j], "alert", (j, None))
    def window(buf, t, h, tot):
        buf.append((t, h, tot)); buf[:] = [b for b in buf if t - b[0] < P["win"] - 1e-6]; H_ = sum(b[1] for b in buf); return H_ >= P["kmin"] and H_ / max(sum(b[2] for b in buf), 1) >= P["frac"]
    first = np.inf; cdone = False; rate = P["rate"] * P["samp"]; lb = P["benign"] * P["samp"]
    while Q:
        t, _, ev, d = heapq.heappop(Q)
        if t > H: break
        if ev == "poll":
            quiet = scheme == "none" or d in crashed or (cdone if scheme == "central" else np.isfinite(alarm[d]) and (scheme != "bfradar" or proposed))
            if not quiet:
                seen = attack(t)[1]; w = min(t, P["T"]); own = lb * w / N
                na = rng.poisson(rate * seen[2, d] * w); ha = rng.binomial(na, seen[3, d] / seen[2, d]) if na else 0      # flows entering here
                nb = rng.poisson(own); hb = rng.binomial(nb, fb[d]); hi, mi = ha + hb, na + nb
                x = max(seen[0, d] - seen[2, d], 0); nt = rng.poisson(rate * x * w); ht = rng.binomial(nt, min(1, max(0, (seen[1, d] - seen[3, d]) / x))) if nt else 0
                n2 = rng.poisson(lb * w - own) if d == vd else 0; h, tot = hi + ht + rng.binomial(n2, fb[d]), mi + nt + n2      # plus transit flows
                if scheme == "central": push(t + c_owd[d], "central", (hi, mi))
                else:
                    S[d] = max(0, S[d] + increment(h, tot, p0[d])); G[d] = max(0, G[d] + increment(hi, mi, p0[d]))
                    fire = S[d] >= AL if P["alarm"] == "cusum" else window(W[d], t, h, tot)
                    if fire and not np.isfinite(alarm[d]):
                        alarm[d] = t; first = min(first, t); learn(d, t + crypto[0], [d]); ta = t + crypto[0]
                        if scheme == "fl_direct" and d not in mute:
                            msgs += N - 1
                            for j in range(N):
                                if j != d: push(ta + owd[d, j] + crypto[1], "alert", (j, d))
                        if scheme == "fl_surge" and not proposed and d not in mute:
                            see = [j for j in range(N) if j not in crashed | mute and j != d and P["rate"] * seen[0, j] + P["benign"] >= P["surge"] * P["benign"]]; msgs += 2 * (N - 1)
                            if len(see) >= f: commit(ta + np.sort(2 * owd[d, see] + sum(crypto))[f - 1] + owd[d, prim], t)
                    if scheme == "bfradar" and not proposed and d not in mute and G[d] >= Rep[d] + 2:   # report every 2 nats of new evidence
                        Rep[d] = G[d]; msgs += N - 1; push(t + owd[d, prim] + sum(crypto), "evidence", (d, G[d]))
            if P["reroute"] and (enf[d] <= t or not P["scrub"] and quiet) and (~ok & (net.S // n == d)).any():      # closed loop: retry while own flows still suffer
                b0 = reroutes; react(d, t)
                if reroutes > b0: ok, okw, D, _ = state(t); hist.append((t, ok, okw, D))
            nx = t + (max(P["T"], .5) if quiet else P["T"])
            if nx <= H: push(nx, "poll", d)
        elif ev == "central" and not cdone:
            h, tot = d; Sc = max(0, Sc + increment(h, tot, p0[0]))
            if Sc >= AL if P["alarm"] == "cusum" else window(Wc, t, h, tot):
                cdone = True; first = t; msgs += N
                for j in range(N): push(t + c_owd[j], "alert", (j, None))
        elif ev == "evidence" and not proposed:
            j, g = d; Ev[j] = g
            if low_sum(Ev, f) >= AF: first = min(first, t); commit(t, t)
        elif ev == "alert": j, who = d; learn(j, t, [who] if who is not None else range(N))
        elif ev == "enforce" and P["scrub"] and not np.isfinite(enf[d]): enf[d] = t; ok, okw, D, _ = state(t); hist.append((t, ok, okw, D))
        elif ev == "reroute" and P["reroute"] and (~ok & (net.S // n == d)).any(): react(d, t); ok, okw, D, _ = state(t); hist.append((t, ok, okw, D))
    w = net.vol; tt = [h[0] for h in hist] + [H]; good = [(w * h[1] * h[2])[hit].sum() / w[hit].sum() for h in hist]; rec = H
    for i in range(len(good) - 1, -1, -1):
        if good[i] >= .95: rec = hist[i][0]
        else: break
    av = sum((b - a) * (w * h[1] * h[2]).sum() / w.sum() for a, b, h in zip(tt, tt[1:], hist)) / H
    en = [min(enf[d], H) for d in {q[0] for q in doms}]
    return dict(recovery=rec, restored=float(rec < H), avail=100 * av, mttd=float(min(first, H)), contained=float(max(en)), shared=shared,
                lat_extra=float((w * (hist[-1][3] - net.base_lat))[hit].sum() / w[hit].sum()), reroutes=reroutes, msgs=msgs, impact=float(w[hit].sum() / w.sum()))
