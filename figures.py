"""All figures. Figs. 1-2 are diagrams; the others are drawn from results/*.csv. PNG at 600 dpi. python figures.py [numbers]"""
import sys, numpy as np, pandas as pd, matplotlib as mpl; mpl.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from stats import ci
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.bbox": "tight", "lines.linewidth": 1.4, "lines.markersize": 5})
C = dict(isolated="#6B6B6B", central="#009E73", fl_local="#C98500", fl_direct="#3A9BD0", fl_surge="#A65FA0", bfradar="#0B4F9E", fedavg="#C8553D")
MK = dict(isolated="s", central="^", fl_local="D", fl_direct="v", fl_surge="P", bfradar="o", fedavg="X")
LS = dict(isolated=":", central="--", fl_local="-.", fl_direct=(0, (1, 1)), fl_surge=(0, (4, 1, 1, 1, 1, 1)), bfradar="-", fedavg="--")
NM = dict(isolated="Isolated", central="Centralized", fl_local="FL, no sharing", fl_direct="Direct alerts", fl_surge="Surge endorsement", bfradar="Evidence fusion (BF-RADAR)", fedavg="FedAvg")
ORD = ["isolated", "fl_local", "central", "fl_direct", "fl_surge", "bfradar"]; DS = ["CICIDS2017", "UNSW-NB15"]; W = 7.2; BLUE = C["bfradar"]
def save(f, n): f.savefig(f"figures/Figure_{n}.png", dpi=600); plt.close(f); print("Figure", n)
def letter(ax, s): ax.text(-.02, 1.05, f"({s})", transform=ax.transAxes, fontweight="bold", fontsize=10, ha="right")
def box(ax, x, y, w, h, t, fc="#FFFFFF", ec="#333333", fs=8, **k):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.08", fc=fc, ec=ec, lw=.9)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, **k)
def arr(ax, a, b, c="#333333", st="-|>", ls="-"): ax.annotate("", b, a, arrowprops=dict(arrowstyle=st, color=c, lw=1.1, ls=ls, shrinkA=0, shrinkB=0))
def read(n): return pd.read_csv(f"results/{n}.csv", keep_default_na=True)

def fig1():
    f, ax = plt.subplots(figsize=(W, 4.6)); ax.set(xlim=(0, 14.4), ylim=(0, 9.2)); ax.axis("off")
    box(ax, .2, 7.2, 14, 1.9, "", "#EAF1FA", BLUE); ax.text(7.2, 8.82, "Permissioned ledger, one replica per controller (PBFT, quorum $q$)", ha="center", va="center", fontsize=9, color=BLUE, fontweight="bold")
    for i, t in enumerate(("Model rule\ndrops an update rejected\nby more than $f$ controllers", "Certificate rule\nsets $p_0$ from the $(f+1)$-th\nlargest reported bound", "Evidence rule\nsums the $N-f$ smallest\nstatistics, tests against $a_{N-f}$")): box(ax, .6 + 4.6 * i, 7.32, 4.0, 1.2, t, fs=7.5)
    for d in range(3):
        x = .2 + 4.85 * d; box(ax, x, .15, 4.3, 6.05, "", "#FAFAFA", "#777777"); ax.text(x + 2.15, 5.92, f"Domain {['1', '2', 'N'][d]}", ha="center", va="center", fontsize=9, fontweight="bold")
        box(ax, x + .2, 4.45, 1.8, 1.1, "Local training,\nvalidation", "#FFF4DC", fs=7.5); box(ax, x + 2.3, 4.45, 1.8, 1.1, "Detector\n(global model)", "#FFF4DC", fs=7.5)
        box(ax, x + .2, 2.55, 1.8, 1.25, "Evidence\n$S_d$ (local)\n$G_d$ (shared)", "#E8F5F0", fs=7.5); box(ax, x + 2.3, 2.55, 1.8, 1.25, "Scrubbing,\nthen rerouting", "#E8F5F0", fs=7.5)
        box(ax, x + .2, .4, 3.9, 1.3, "SD-WAN edges and links\n(sampled records, link counters)", "#EEEEEE", fs=7.5)
        arr(ax, (x + 2.0, 5.0), (x + 2.3, 5.0)); arr(ax, (x + 2.6, 4.45), (x + 1.7, 3.8)); arr(ax, (x + 2.0, 3.17), (x + 2.3, 3.17)); arr(ax, (x + 1.1, 1.7), (x + 1.1, 2.55)); arr(ax, (x + 3.2, 2.55), (x + 3.2, 1.7))
        arr(ax, (x + 1.1, 6.2), (x + 1.1, 7.2), BLUE); arr(ax, (x + 3.2, 7.2), (x + 3.2, 6.2), BLUE)
        ax.text(x + 1.25, 6.7, "votes,\nevidence", fontsize=7.5, color=BLUE, va="center"); ax.text(x + 3.35, 6.7, "model,\n$p_0$, block", fontsize=7.5, color=BLUE, va="center")
    for x in (4.5, 9.35): arr(ax, (x, 1.05), (x + .55, 1.05), "#333333", "<|-|>")
    save(f, 1)
def fig2():
    f, ax = plt.subplots(figsize=(W, 4.0)); ax.set(xlim=(0, 14.4), ylim=(0, 8.9)); ax.axis("off")
    L = {"Victim domain\ncontroller": 1.6, "Source domain\ncontroller": 5.3, "Primary\nreplica": 9.0, "Every other\ncontroller": 12.7}; xs = list(L.values())
    for n, x in L.items(): box(ax, x - 1.25, 7.9, 2.5, .9, n, "#EAF1FA", BLUE); ax.plot([x, x], [.1, 7.9], color="#AAAAAA", lw=.8, zorder=0)
    def note(x, y, t, c="#FFF4DC", w=2.7, h=.8): box(ax, x - w / 2, y - h / 2, w, h, t, c, fs=7.5)
    def msg(a, b, y, t, dy=.3, at=.5): arr(ax, (a, y), (b, y - dy), BLUE); ax.text(a + (b - a) * at, y - dy * at + .24, t, fontsize=7.5, ha="center", va="bottom", bbox=dict(fc="white", ec="none", pad=.5))
    note(xs[0], 7.2, "$G_d$ and $S_d$ grow\nwith each poll"); note(xs[1], 7.2, "$G_d$ grows slowly\n(few records)")
    msg(xs[1], xs[2], 6.35, "signed evidence"); msg(xs[0], xs[2], 5.75, "signed evidence", .45, .25)
    note(xs[0], 4.7, "$S_d \\geq a_1$: scrubbing\nstarts, no ledger wait", "#E8F5F0", 3.0); note(xs[2], 4.55, "sum of $N-f$ smallest\n$\\geq a_{N-f}$: propose", w=3.0)
    msg(xs[2], xs[3], 3.8, "block with reports"); note(xs[3], 2.95, "check signatures,\nrecompute the sum", w=2.8); note(xs[2], 2.45, "prepare, commit\n($q$ votes)", w=2.6)
    msg(xs[2], xs[1], 1.75, "committed", .3); msg(xs[2], xs[3], 1.75, "committed", .3)
    for x in (xs[1], xs[3]): note(x, .85, "scrubbing, then\nrerouting if needed", "#E8F5F0", 2.8)
    save(f, 2)
def points(ax, x, G, s, c=None, mk=None, ls=None, lab=None, k=1, **o):
    M = np.array([ci(g) for g in G]) * k; ax.errorbar(x, M[:, 0], [M[:, 0] - M[:, 2], M[:, 3] - M[:, 0]], color=c or C[s], marker=mk or MK[s], ls=ls or LS[s], capsize=2, label=lab or NM[s], **o)
def logy(ax, t=(.3, 1, 3, 10, 30, 60), lim=(.2, 75)): ax.set_yscale("log"); ax.set_yticks(t, [f"{x:g}" for x in t]); ax.minorticks_off(); ax.set_ylim(lim); ax.grid(axis="y", color="#E5E5E5", lw=.6); ax.set_axisbelow(True)
def fig3():
    """Recovery and full containment by sharing rule at 1% sampling; dots are replicates."""
    n = read("network"); n = n[n.variant.isna() & (n.alarm == "cusum") & (n.samp == .01)]; f, ax = plt.subplots(2, 2, figsize=(W, 4.9), sharey=True, layout="constrained")
    for i, (m, l, t) in enumerate((("recovery", "Recovery time (s)", (1, 2, 5, 10, 20, 40)), ("contained", "Time to full containment (s)", (1, 2, 5, 10, 20, 60)))):
        for j, ds in enumerate(DS):
            a = ax[i, j]
            for y, s in enumerate(ORD[::-1]):
                v = np.sort(n[(n.data == ds) & (n.scheme == s)][m]); a.scatter(v, y + np.linspace(-.28, .28, len(v)), s=7, color=C[s], alpha=.55, lw=0); q = ci(v)
                a.errorbar(q[0], y, xerr=[[q[0] - q[2]], [q[3] - q[0]]], color="black", marker=MK[s], ms=5, capsize=3, lw=1.2)
            a.set_xscale("log"); a.set_xticks(t, [str(x) for x in t]); a.minorticks_off(); a.set_xlim(.9, 65); a.set_yticks(range(6), [NM[s].replace("Evidence fusion (BF-RADAR)", "BF-RADAR") for s in ORD[::-1]]); a.grid(axis="x", color="#E5E5E5", lw=.6); a.set_axisbelow(True)
            a.set_title(ds, fontsize=9, loc="left", x=.04); letter(a, "abcd"[2 * i + j]); a.set_xlabel(l)
    save(f, 3)
def fig4():
    """Forged alerts against flash crowds; exceedance of the fused statistic against the bound."""
    g = read("forged"); b = read("bound"); f, ax = plt.subplots(1, 2, figsize=(W, 3.3), layout="constrained"); R = sorted(g.crowd.unique()); x = range(len(R)); a = ax[0]
    for c, s in (("direct", "fl_direct"), ("surge", "fl_surge"), ("fused", "bfradar")): a.plot(x, [100 * g[g.crowd == r][c].mean() for r in R], color=C[s], marker=MK[s], ls=LS[s], label=NM[s].replace("Evidence fusion (BF-RADAR)", "BF-RADAR"), clip_on=False, zorder=5)
    a.set_xticks(x, [f"{r:,}" for r in R]); a.set_xlabel("Flash crowd (extra benign flows per second)"); a.set_ylabel("Forged alerts that trigger\naction elsewhere (%)"); a.set_ylim(-3, 104); a.legend(loc="center right", bbox_to_anchor=(1, .5), frameon=True, facecolor="white", edgecolor="none", framealpha=1); letter(a, "a"); a.grid(axis="y", color="#E5E5E5", lw=.6)
    a = ax[1]; a.plot([7e-5, .15], [7e-5, .15], color="black", lw=1.2, label="Bound of Theorem 1"); b = b[b.p0 == .18]
    for N, c, mk in ((4, "#3A9BD0", "o"), (7, "#C98500", "s"), (13, "#A65FA0", "^")):
        q = b[(b.N == N) & (b.colluders > 0) & (b.fused > 0)].sort_values("alpha"); k = int(b[(b.N == N)].f.iloc[0]); a.plot(q.alpha, q.fused, color=c, marker=mk, label=f"$N={N}$, {k} Byzantine")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel(r"Chosen error level $\alpha$"); a.set_ylabel("Observed frequency of false\nfused alerts at a poll"); a.legend(loc="upper left", fontsize=7.5); a.set_ylim(3e-6, 1); letter(a, "b"); save(f, 4)
def fig5():
    """Poisoning."""
    p = read("poisoning"); O = ["avg", "median", "gate"]; f, ax = plt.subplots(2, 3, figsize=(W, 4.5), sharey=True, sharex=True, layout="constrained")
    for i, ds in enumerate(DS):
        for j, (a, t) in enumerate((("flip", "label flipping"), ("scale", "reversed update"), ("adaptive", "adaptive attack"))):
            for k, g in enumerate(O):
                v = np.sort(p[(p.data == ds) & (p.attack == a) & (p["agg"] == g)].f1); c = [C["fedavg"], "#6B6B6B", BLUE][k]; ax[i, j].scatter(k - .14 + np.linspace(-.14, .14, len(v)), v, s=7, color=c, alpha=.5, lw=0); m = ci(v)
                ax[i, j].errorbar(k + .2, m[0], [[m[0] - m[2]], [m[3] - m[0]]], color=c, marker=["X", "s", "o"][k], ms=5, capsize=3)
            ax[i, j].set_xticks(range(3), ["FedAvg", "Median", "Quorum\nvalidation"]); ax[i, j].set_title(f"{ds}, {t}", fontsize=8.5, loc="left", x=.02); letter(ax[i, j], "abcdef"[3 * i + j]); ax[i, j].set_ylim(-.03, 1.04)
        ax[i, 0].set_ylabel("F1-score")
    save(f, 5)
def fig6():
    """Sampling sweep of the sequential test; window rule against the sequential test at 1% sampling."""
    s = read("sensitivity"); s = s[(s.alarm == "cusum") & (s.param == "samp")]; w = read("window"); w = w[(w.data == "CICIDS2017") & (w.samp == .01) & (w.scheme == "fl_surge")]; n = read("network"); n = n[n.variant.isna() & (n.data == "CICIDS2017") & (n.samp == .01) & (n.alarm == "cusum")]
    f, ax = plt.subplots(1, 2, figsize=(W, 3.5), sharey=True, layout="constrained"); a = ax[0]
    for q in ("fl_local", "central", "fl_direct", "fl_surge", "bfradar"): g = s[s.scheme == q].groupby("value").recovery; points(a, np.array(list(g.groups)) * 100, [x for _, x in g], q, lab=NM[q].replace("Evidence fusion (BF-RADAR)", "BF-RADAR"))
    a.set_xscale("log"); a.set_xticks([.3, 1, 3, 10, 30], ["0.3", "1", "3", "10", "30"]); a.xaxis.minorticks_off(); logy(a, lim=(.15, 75)); a.set_xlabel("Sampling rate (%)"); a.set_ylabel("Recovery time (s)"); a.legend(fontsize=7.5, loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=1); letter(a, "a"); a = ax[1]
    for k, c, mk in ((10, C["fedavg"], "X"), (5, "#C98500", "D")): g = w[w.kmin == k].groupby("win").recovery; points(a, range(len(g.groups)), [x for _, x in g], None, c, mk, "-", f"Window rule, {k} records")
    for q, l in (("fl_surge", "Sequential test, surge endorsement"), ("bfradar", "BF-RADAR")): a.axhline(n[n.scheme == q].recovery.mean(), color=C[q], ls=LS[q], lw=1.4, label=l)
    a.set_xticks(range(5), ["0.5", "1", "2", "5", "10"]); logy(a, lim=(.15, 75)); a.set_xlabel("Window length (s)"); a.legend(fontsize=7.5, loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=1); letter(a, "b"); save(f, 6)
def fig7():
    """Sensitivity."""
    s = read("sensitivity"); s = s[s.alarm == "cusum"]; f, ax = plt.subplots(2, 3, figsize=(W, 4.8), layout="constrained"); ax = ax.ravel()
    for i, (p, l, lg) in enumerate((("nsrc", "Attack sources (1% sampling)", 1), ("inten", "Attack volume relative to\nthe bottleneck (1% sampling)", 0), ("N", "Domains (1% sampling)", 0), ("owd", "Mean controller delay (ms)", 0), ("B", "Block interval (s)", 0))):
        for q in ORD:
            g = s[(s.param == p) & (s.scheme == q)]
            if len(g): g = g.groupby("value").recovery; points(ax[i], list(g.groups), [x for _, x in g], q)
        v = sorted(s[s.param == p].value.unique()); logy(ax[i]); ax[i].set_xlabel(l)
        if lg: ax[i].set_xscale("log")
        ax[i].set_xticks(v, ["" if x == .1 and p == "B" else f"{x:g}" for x in v]); ax[i].xaxis.minorticks_off(); letter(ax[i], "abcdef"[i])
    for p, c, mk, ls, l in (("evade", BLUE, "o", "-", "Scrubbing and rerouting"), ("evade_noreroute", C["fedavg"], "X", "--", "Scrubbing only")):
        g = s[s.param == p].groupby("value").restored; points(ax[5], np.array(list(g.groups)) * 100, [x for _, x in g], None, c, mk, ls, l, 100)
    ax[5].set_xlabel("Attack flows that evade\nthe detector (%)"); ax[5].set_ylabel("Recovered attacks (%)"); ax[5].legend(fontsize=7, loc="lower left"); ax[5].set_ylim(0, 105); letter(ax[5], "f")
    for i in (0, 3): ax[i].set_ylabel("Recovery time (s)")
    H = {}; [H.update(dict(zip(*a.get_legend_handles_labels()[::-1]))) for a in ax[:5]]; f.legend(H.values(), [k.replace("Evidence fusion (BF-RADAR)", "BF-RADAR") for k in H], loc="outside lower center", ncols=6, columnspacing=1.2); save(f, 7)
if __name__ == "__main__":
    for k in (sys.argv[1:] or [n[3:] for n in list(globals()) if n[:3] == "fig" and n[3:].isdigit()]): globals()[f"fig{k}"]()
