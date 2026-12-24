"""Computes every number quoted in the text and tables of the paper from results/. python paper_values.py writes paper_values.json"""
import json, numpy as np, pandas as pd
from stats import ci, paired, holm
R = lambda n: pd.read_csv(f"results/{n}.csv", keep_default_na=True)
DS = {"C": "CICIDS2017", "U": "UNSW-NB15"}; SC = dict(I="isolated", L="fl_local", C="central", D="fl_direct", S="fl_surge", B="bfradar"); SM = dict(L=.01, H=.1)
def sg(x, f): return f"{x:+.{f}f}".replace("-", "−")
def values():
    V = {}; m = json.load(open("results/meta.json")); n = R("network"); n["variant"] = n.variant.fillna(""); n["alarm"] = n.alarm.fillna("")
    V["REPS"] = m["replicates"]; V["SIGN"] = f"{m['sign_ms']:.2f}"; V["VERIFY"] = f"{m['verify_ms']:.2f}"
    for d, ds in DS.items():
        q = m["data"][ds]; V[d + "_REC"] = f"{q['records']:,}"; V[d + "_PAR"] = f"{q['params']:,}"
    c = m["data"]["CICIDS2017"]["classes"]
    V["C_CLASSES"] = f"{c['BENIGN']:,} benign, {c['DoS']:,} denial of service, {c['WebAttack']:,} web attack, {c['BruteForce']:,} brute force, {c['Bot']:,} bot, {c['PortScan']} port scan and {c['Infiltration']} infiltration"
    ps = []
    for d, ds in DS.items():                                              # main comparison, sequential rule
        for w, sm in SM.items():
            b = n[(n.variant == "") & (n.data == ds) & (n.samp == sm)]; z = b[b.scheme == "none"]; V[f"{d}N_AV"] = f"{z.avail.mean():.2f}"; V[f"{d}N_IMP"] = f"{100 * z.impact.mean():.1f}"
            b = b[b.alarm == "cusum"]
            for s, sch in SC.items():
                g = b[b.scheme == sch]; k = f"{d}{s}_{w}_"
                for t, col, f in (("R", "recovery", 2), ("K", "contained", 2), ("M", "rec_med", 2), ("A", "avail", 2), ("D", "mttd", 2)): V[k + t] = f"{g[col].mean():.{f}f}"; V[k + t + "SD"] = f"{g[col].std():.{f}f}"
                V[k + "P"] = f"{100 * g.restored.mean():.1f}"; V[k + "MSG"] = f"{g.msgs.mean():.0f}"; V[k + "SH"] = f"{1e3 * g.shared.mean():.0f}" if g.shared.notna().any() else ""
            fam = []
            for col, t in (("recovery", "R"), ("contained", "K")):
                P = b.pivot(index="rep", columns="scheme", values=col)
                for s in "ILCDS": x = paired(P.bfradar, P[SC[s]]); fam.append((f"{d}{s}_{w}_{t}", x)); V[f"{d}{s}_{w}_{t}DIF"] = f"{sg(x['diff'], 2)} [{sg(x['lo'], 2)}, {sg(x['hi'], 2)}]"; V[f"{d}{s}_{w}_{t}ABS"] = f"{abs(x['diff']):.2f}"
            for (k, x), h in zip(fam, holm([x["p"] for _, x in fam])): V[k + "P_HOLM"] = "<0.001" if h < .001 else f"{h:.3f}" if h < .1 else f"{h:.2f}"
        V[d + "D_DIFF"], V[d + "D_DIFFH"] = V[f"{d}D_L_RABS"], V[f"{d}D_H_RABS"]
        for v in ("no_reroute", "no_scrub", "poisoned_avg", "poisoned_gate"):
            g = n[(n.variant == v) & (n.data == ds)]; V[f"{d}V_{v}"] = f"{g.recovery.mean():.2f}"; V[f"{d}VP_{v}"] = f"{100 * g.restored.mean():.1f}"; V[f"{d}VA_{v}"] = f"{g.avail.mean():.2f}"
    e = R("detection"); e["alpha"] = e.alpha.astype(str)
    for (ds, a, s), g in e.groupby(["data", "alpha", "scheme"]):
        k = f"F_{ds[0]}{dict(IID='I').get(a, a.replace('.', ''))}_{s}_"
        for t, col in (("F", "f1"), ("Q", "macro_recall")): V[k + t] = f"{g[col].mean():.3f}"; V[k + t + "SD"] = f"{g[col].std():.3f}"
        V[k + "FPR"] = f"{100 * g.fpr.mean():.1f}"; V[k + "DOS"] = f"{100 * g.r_DoS.mean():.1f}"
        if s == "isolated": V[k + "WORST"] = f"{g.worst.mean():.3f}"
        if s == "bfradar": V[k + "KEPT"] = f"{100 * g.kept.mean():.1f}"
    p = R("poisoning")
    for (ds, a, g), x in p.groupby(["data", "attack", "agg"]):
        k = f"P_{ds[0]}_{a}_{g}_"; V[k + "F"] = f"{x.f1.mean():.3f}"; V[k + "MIN"] = f"{x.f1.min():.2f}"
        if g == "gate": V[k + "BAD"] = f"{100 * x.kept_bad.mean():.1f}"; V[k + "GOOD"] = f"{100 * x.kept_good.mean():.1f}"
    f = R("falsealarm")
    for (ds, md, r), x in f.groupby(["data", "model", "p0rule"]):
        k = f"A_{ds[0]}_{'c' if md == 'clean' else 'p'}{r[0]}_"; V[k + "P0"] = f"{x.p0.mean():.3f}"; V[k + "REF"] = f"{100 * x.refused.mean():.0f}"; V[k + "FPR"] = f"{100 * x.fpr.mean():.1f}"
        for tr, u in (("steady", "S"), ("flash crowd", "W")):
            y = x[x.traffic == tr]
            for col, z, c0 in (("local", "L", 0), ("fused", "F0", 0), ("fused", "F1", 1)): q = 100 * y[y.colluders == c0][col].mean(); V[k + u + z] = "0" if q == 0 else "<0.01" if q < .01 else f"{q:.2f}" if q < 1 else f"{q:.1f}"
            V[k + u + "MAX"] = f"{100 * y[y.colluders == 1].fused.max():.0f}"
    g = R("forged"); V["FG_FMAX"] = f"{100 * g.fused.max():.2f}"; V["FG_RUNS"] = f"{len(g) * 1000:,}"
    for c0, x in g.groupby("crowd"): V[f"FG_S{c0}"] = f"{100 * x[x.data == 'CICIDS2017'].surge.mean():.0f}"
    w = R("window")
    for (ds, sm, s, k, L), x in w.groupby(["data", "samp", "scheme", "kmin", "win"]):
        q = f"W_{ds[0]}{'L' if sm < .05 else 'H'}_{SC_INV[s]}_{k}_{L:g}".replace(".", ""); V[q] = f"{x.recovery.mean():.2f}"; V[q + "_P"] = f"{100 * x.restored.mean():.0f}"; V[q + "_FC"] = f"{100 * x.false_crowd.mean():.1f}"; V[q + "_FCMAX"] = f"{100 * x.false_crowd.max():.0f}"
    s = R("sensitivity"); s = s[s.alarm == "cusum"]
    for (pr, v, q), x in s.groupby(["param", "value", "scheme"]):
        k = f"S_{pr}_{v:g}_{SC_INV[q]}"; V[k] = f"{x.recovery.mean():.2f}"; V[k + "_P"] = f"{100 * x.restored.mean():.0f}"; V[k + "_K"] = f"{x.contained.mean():.1f}"; V[k + "_MSG"] = f"{x.msgs.mean():.0f}"; V[k + "_SH"] = f"{1e3 * x.shared.mean():.0f}" if x.shared.notna().any() else ""
    b = R("bound"); V["BD_RATIO"] = f"{(b.fused / b.alpha).max():.2f}"; V["BD_LRATIO"] = f"{(b.local / b.alpha).max():.2f}"
    z = m["data"]["CICIDS2017"]["params"]; V["MB4"] = f"{4 * z * 12 / 1e6:.2f}"; V["MBS"] = f"{8 * z * 4 / 1e6:.2f}"; V["MB13"] = f"{4 * z * 156 / 1e6:.1f}"
    return V
SC_INV = {v: k for k, v in SC.items()}
if __name__ == "__main__": json.dump(values(), open("paper_values.json", "w"), indent=0, ensure_ascii=False); print("paper_values.json written")
