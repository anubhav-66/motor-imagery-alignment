"""
Group A analyses (CPU only, uses per-subject results already produced):
  1. Regenerate Appendix A (Wilcoxon stat, p, Holm p, bootstrap CI, dz) from raw CSVs
  2. Seed-consistent k=30 vs k=0 comparisons (seed-0 only on both sides)
  3. TOST equivalence tests among aligned decoders (margins 2, 3, 5 pts)

Usage:  python groupA_analysis.py  <dir containing the CSVs>  [outdir]
Needs:  results_full_b093a3.csv (main 4B)  and  results_full.csv (CBraMod 4E)
"""
import sys, itertools, numpy as np, pandas as pd
from scipy import stats

D   = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = sys.argv[2] if len(sys.argv) > 2 else "."
RNG = np.random.default_rng(0)
NB  = 5000

main = pd.read_csv(f"{D}/results_full_b093a3.csv")
cbm  = pd.read_csv(f"{D}/results_full.csv")
main = main[main.eval_set == "run3"]
cbm  = cbm[cbm.eval_set == "run3"]

def subj(df, seeds=None, **flt):
    """per-subject mean accuracy (pts), averaged over draws (and seeds) -> Series indexed by subject"""
    m = np.ones(len(df), bool)
    for k, v in flt.items():
        m &= (df[k] == v).values
    if seeds is not None and "seed" in df:
        m &= df.seed.isin(seeds).values
    s = df[m].groupby("subject").acc.mean() * 100
    assert len(s) == 105, (flt, len(s))
    return s.sort_index()

def M(task, model, variant, setting, k, seeds=None):
    return subj(main, seeds, task=task, model=model, variant=variant, setting=setting, k=k)
def C(task, init, variant, setting, k):
    return subj(cbm, task=task, init=init, variant=variant, setting=setting, k=k)

def stat_row(a, b):
    d = (a - b).values
    ci = np.percentile(d[RNG.integers(0, len(d), (NB, len(d)))].mean(1), [2.5, 97.5])
    try:
        w = stats.wilcoxon(d)
        W, p = float(w.statistic), float(w.pvalue)
    except ValueError:
        W, p = np.nan, 1.0
    return dict(delta=d.mean(), ci_lo=ci[0], ci_hi=ci[1], dz=d.mean() / d.std(ddof=1), W=W, p=p)

def holm(ps):
    ps = np.asarray(ps); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1, run)
    return adj

# ------------------------------------------------------------------ comparisons
def families(t):
    Z = lambda mod, var: M(t, mod, var, "zero-shot", 0)
    ft = lambda mod, var, k: M(t, mod, var, "pretrain+FT", k)
    sc = lambda mod, k: M(t, mod, "raw", "scratch", k)
    csp0, ea_csp = M(t, "CSP+LDA", "-", "pooled", 0), M(t, "EA+CSP+LDA", "-", "pooled", 0)
    ts0, ea_ts   = M(t, "TS+LR", "-", "pooled", 0), M(t, "EA+TS+LR", "-", "pooled", 0)
    csp30 = M(t, "CSP+LDA", "-", "subject-specific", 30)
    E, Er, S, Sr = Z("EEGNet", "EA"), Z("EEGNet", "raw"), Z("ShallowConvNet", "EA"), Z("ShallowConvNet", "raw")
    Z0 = lambda mod, var: M(t, mod, var, "zero-shot", 0, [0])   # seed-0 k=0 network (fine-tuning starts from it)
    A = {  # main family (18)
     "EA+CSP − CSP": (ea_csp, csp0), "EA+TS − TS": (ea_ts, ts0),
     "EA+EEGNet − EEGNet": (E, Er), "EA+ShallowConvNet − ShallowConvNet": (S, Sr),
     "EA+EEGNet − EA+CSP": (E, ea_csp), "EA+EEGNet − EA+TS": (E, ea_ts),
     "EA+ShallowConvNet − EA+CSP": (S, ea_csp), "EA+EEGNet − EA+ShallowConvNet": (E, S),
     "EA+EEGNet, k=30 − k=0": (ft("EEGNet", "EA", 30), Z0("EEGNet", "EA")),
     "EA+ShallowConvNet, k=30 − k=0": (ft("ShallowConvNet", "EA", 30), Z0("ShallowConvNet", "EA")),
     "EEGNet (raw), k=30 − k=0": (ft("EEGNet", "raw", 30), Z0("EEGNet", "raw")),
     "ShallowConvNet (raw), k=30 − k=0": (ft("ShallowConvNet", "raw", 30), Z0("ShallowConvNet", "raw")),
     "EEGNet, pretrain+FT − scratch, k=8": (ft("EEGNet", "raw", 8), sc("EEGNet", 8)),
     "EEGNet, pretrain+FT − scratch, k=30": (ft("EEGNet", "raw", 30), sc("EEGNet", 30)),
     "ShallowConvNet, pretrain+FT − scratch, k=8": (ft("ShallowConvNet", "raw", 8), sc("ShallowConvNet", 8)),
     "ShallowConvNet, pretrain+FT − scratch, k=30": (ft("ShallowConvNet", "raw", 30), sc("ShallowConvNet", 30)),
     "EA+CSP (0 labels) − subject-specific CSP (30 labels)": (ea_csp, csp30),
     "EA+EEGNet (k=30) − subject-specific CSP (k=30)": (ft("EEGNet", "EA", 30), csp30)}
    X = {  # exploratory (4)
     "Subject-specific CSP (k=30) − EEGNet raw (k=30)": (csp30, ft("EEGNet", "raw", 30)),
     "Subject-specific CSP (k=30) − ShallowConvNet raw (k=30)": (csp30, ft("ShallowConvNet", "raw", 30)),
     "EA+EEGNet (k=30) − EA+CSP (0 labels)": (ft("EEGNet", "EA", 30), ea_csp),
     "EA+ShallowConvNet (k=30) − EA+CSP (0 labels)": (ft("ShallowConvNet", "EA", 30), ea_csp)}
    cE, cR = C(t, "pretrained", "EA", "zero-shot", 0), C(t, "pretrained", "raw", "zero-shot", 0)
    B = {  # CBraMod (8)
     "EA+CBraMod − EA+EEGNet": (cE, E), "EA+CBraMod − EA+CSP": (cE, ea_csp),
     "CBraMod − EEGNet (no alignment)": (cR, Er),
     "Pretrained − random init., no alignment": (cR, C(t, "scratch", "raw", "zero-shot", 0)),
     "Pretrained − random init., with EA": (cE, C(t, "scratch", "EA", "zero-shot", 0)),
     "EA+CBraMod, k=8 − k=0": (C(t, "pretrained", "EA", "pretrain+FT", 8), cE),
     "EA+CBraMod, k=30 − k=0": (C(t, "pretrained", "EA", "pretrain+FT", 30), cE),
     "EA+CBraMod k=30 − EA+EEGNet k=30": (C(t, "pretrained", "EA", "pretrain+FT", 30), ft("EEGNet", "EA", 30))}
    return {"A–E main (18)": A, "Exploratory (4)": X, "CBraMod (8)": B}

rows = []
for t in ["HF", "LR"]:
    for fam, comps in families(t).items():
        r = [dict(task=t, family=fam, comparison=n, **stat_row(a, b)) for n, (a, b) in comps.items()]
        adj = holm([x["p"] for x in r])
        for x, pa in zip(r, adj): x["p_holm"] = pa; x["sig"] = pa < 0.05
        rows += r
# derived interaction contrast used in Table 4 (reported unadjusted; also Holm over CBraMod family + this contrast)
inter = []
for t in ["HF", "LR"]:
    cE, cR = C(t, "pretrained", "EA", "zero-shot", 0), C(t, "pretrained", "raw", "zero-shot", 0)
    E, Er = M(t, "EEGNet", "EA", "zero-shot", 0), M(t, "EEGNet", "raw", "zero-shot", 0)
    inter.append(dict(task=t, comparison="Gain from EA: CBraMod − EEGNet", **stat_row(cE - cR, E - Er)))
pd.DataFrame(inter).round(4).to_csv(f"{OUT}/interaction_contrast.csv", index=False)
import scipy; print("SciPy", scipy.__version__)
app = pd.DataFrame(rows)
app.round(4).to_csv(f"{OUT}/appendixA_regenerated.csv", index=False)

# ------------------------------------------------------------------ 2. seed consistency (LR has 3 seeds at k=0)
sc_rows = []
for mod, var in [("EEGNet", "EA"), ("EEGNet", "raw"), ("ShallowConvNet", "EA"), ("ShallowConvNet", "raw")]:
    ft30 = M("LR", mod, var, "pretrain+FT", 30)                      # seed 0 only (as in paper)
    for lab, seeds in [("k=0 = mean of 3 seeds (paper)", None), ("k=0 = seed 0 only (matched)", [0])]:
        z = M("LR", mod, var, "zero-shot", 0, seeds)
        sc_rows.append(dict(model=f"{var} {mod}", k0_basis=lab, k0_mean=z.mean(), k30_mean=ft30.mean(), **stat_row(ft30, z)))
seed_tab = pd.DataFrame(sc_rows)
# also: main between-model contrasts on LR with seed-0-only zero-shot
for lab, seeds in [("3-seed", None), ("seed-0", [0])]:
    E = M("LR", "EEGNet", "EA", "zero-shot", 0, seeds); ec = M("LR", "EA+CSP+LDA", "-", "pooled", 0)
    seed_tab = pd.concat([seed_tab, pd.DataFrame([dict(model="EA+EEGNet − EA+CSP (LR)", k0_basis=lab, **stat_row(E, ec))])])
seed_tab.round(4).to_csv(f"{OUT}/seed_consistency.csv", index=False)

# ------------------------------------------------------------------ 3. TOST equivalence
def tost(d, margin, alpha=0.05):
    n, m, se = len(d), d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    p_lo = 1 - stats.t.cdf((m + margin) / se, n - 1)   # H0: mean <= -margin
    p_hi = stats.t.cdf((m - margin) / se, n - 1)       # H0: mean >=  margin
    ci90 = m + np.array([-1, 1]) * stats.t.ppf(1 - alpha, n - 1) * se
    return max(p_lo, p_hi), ci90
tr = []
for t in ["LR", "HF"]:
    Z = lambda mod, var: M(t, mod, var, "zero-shot", 0)
    dec = {"EA+CSP+LDA": M(t, "EA+CSP+LDA", "-", "pooled", 0),
           "EA+EEGNet": Z("EEGNet", "EA"), "EA+ShallowConvNet": Z("ShallowConvNet", "EA"),
           "EA+CBraMod": C(t, "pretrained", "EA", "zero-shot", 0),
           "EA+TS+LR": M(t, "EA+TS+LR", "-", "pooled", 0)}
    for (an, a), (bn, b) in itertools.combinations(dec.items(), 2):
        d = (a - b)
        for mg in (2, 3, 5):
            p, ci = tost(d, mg)
            tr.append(dict(task=t, A=an, B=bn, margin=mg, diff=d.mean(), ci90_lo=ci[0], ci90_hi=ci[1], p_tost=p))
tt = pd.DataFrame(tr)
tt["p_tost_holm"] = np.nan
for (t, mg), g in tt.groupby(["task", "margin"]):
    tt.loc[g.index, "p_tost_holm"] = holm(g.p_tost.values)
tt["equivalent"] = tt.p_tost_holm < 0.05
tt.round(4).to_csv(f"{OUT}/tost_equivalence.csv", index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60); pd.set_option("display.max_rows", 200)
print("\n=== APPENDIX A (regenerated) ==="); print(app.drop(columns="family").round(4).to_string(index=False))
print("\n=== SEED CONSISTENCY ===");        print(seed_tab.round(3).to_string(index=False))
print("\n=== TOST (core 3 decoders + Holm) ==="); 
core = tt[tt.A.isin(["EA+CSP+LDA","EA+EEGNet","EA+CBraMod"]) & tt.B.isin(["EA+CSP+LDA","EA+EEGNet","EA+CBraMod"])]
print(core.round(4).to_string(index=False))
