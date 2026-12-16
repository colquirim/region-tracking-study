#!/usr/bin/env python3
"""
Analysis of the consent-banner experiment (experiment.py output).

Needs:  pip install pandas numpy scipy matplotlib

Typical use (main rounds, Swiss VPN control; results.csv, the pre-screen file that already holds the
California US rows, is picked up automatically for the click-asymmetry / button-size measures):

  python3 analyze.py --rounds exp_r1.csv exp_r2.csv exp_r3.csv \
      --control exp_chvpn.csv --shortlist banners_shortlist.txt --outdir analysis

  Pre-screen options:  --prescreen FILE [FILE ...]   use other pre-screen file(s) instead of results.csv
                       --no-prescreen                 skip those two measures entirely
                       (If a site/region appears more than once in the pre-screen files, the newest row wins.)

  # one round only?  python3 analyze.py --rounds exp_r1.csv --repeat exp_r1_repeat.csv ...

Manual banner coding (pre-ticked boxes, confirmshaming, visual prominence):

  python3 analyze.py --rounds exp_r1.csv ... --make-coding-template     # writes coding_template.csv
  (fill it in from the screenshots, save as coding.csv, then add  --coding coding.csv  to the main command)
  python3 analyze.py --kappa coding.csv coding_second_pass.csv            # intra-rater reliability

What it does
  1. Loads every round, drops visits whose VPN exit was not verified, keeps the newest row per
     site/region/round, and records everything it dropped (data_quality.txt).
  2. Collapses the rounds to one value per site and region: median for counts, majority for yes/no.
  3. Runs, per measure: an overall test across the four regions (Cochran's Q for yes/no,
     Friedman for counts) and pairwise tests (McNemar / Wilcoxon). Three pairs are PLANNED
     (DE-US, CH-DE, HK-US) and get a Holm correction; the other three are exploratory.
  4. Tests "does rejecting reduce tracking" inside each region (Wilcoxon, before vs after).
  5. Checks the method: repeatability between rounds, and Swiss direct vs Swiss VPN.
  6. Writes tables, figures and a plain-language summary.txt into --outdir.

Only sites measured in ALL regions are used for the across-region tests (the number is reported).
"""
import argparse
import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

REGIONS = ["DE", "CH", "HK", "US"]
LABEL = {"DE": "DE", "CH": "CH", "HK": "HK", "US": "US (CA)"}
PLANNED = [("DE", "US"), ("CH", "DE"), ("HK", "US")]
PHASES = ["pre", "click", "reload"]
STATS = ["requests", "third_party_requests", "third_party_domains",
         "tracking_requests", "tracking_domains"]
VALID_OUTCOMES = {"rejected", "banner, reject not completed", "no banner or opt-out found"}
CODING_COLS = ["pre_ticked", "confirmshaming", "accept_more_prominent"]
CODEBOOK = """Codebook (1 = yes, 0 = no; leave blank if you cannot tell):
  pre_ticked              any optional category (analytics, ads, ...) is already switched on in the banner or its settings screen
  confirmshaming          the wording of the choices guilt-trips or shames (e.g. 'No, I don't care about my privacy')
  accept_more_prominent   the accept button is clearly more eye-catching than the reject option (size, colour, position)"""
SEED = 2026

CATS = ["clean", "partial", "ineffective", "no tracking before", "no reject possible", "no mechanism seen"]
CAT_COLOR = {  # Okabe-Ito colour-blind-safe palette
    "clean": "#009E73", "partial": "#E69F00", "ineffective": "#D55E00",
    "no tracking before": "#56B4E9", "no reject possible": "#999999", "no mechanism seen": "#E8E8E8",
}

NUM_COLS = (["reject_clicks", "pre_cookies", "pre_third_party_cookies", "reload_cookies",
             "reload_third_party_cookies", "tracking_requests_change", "tracking_domains_change",
             "tracking_domains_reduction_pct", "new_tracking_domains_after_reject",
             "third_party_domains_change"]
            + [f"{p}_{s}" for p in PHASES for s in STATS])
BOOL_COLS = ["banner_pre", "reject_done", "banner_gone_after_click", "banner_after_reload"]


# ---------------------------------------------------------------- formatting --
def fp(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "n/a"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def fn(x, d=2):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def verdict(p):
    if p is None or np.isnan(p):
        return "cannot be assessed"
    return "consistent with a difference" if p < 0.05 else "no detectable difference at this sample size"


# -------------------------------------------------------------------- loading --
def read_csv(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    df["source_file"] = Path(path).stem
    return df


def to_float_bool(s):
    return s.map({"True": 1.0, "true": 1.0, "False": 0.0, "false": 0.0}).astype(float)


def clean_visits(df, label, log, allow_unverified=False, persist_thr=1):
    """Normalise one table of visits (one row per visit) and derive per-visit variables."""
    n0 = len(df)
    df = df.copy()
    df["company"] = df["company"].str.strip()
    df["region"] = df["region"].str.strip().str.upper()
    lab = df["run_label"].str.strip() if "run_label" in df else pd.Series("", index=df.index)
    df["round_id"] = lab.where(lab != "", df["source_file"])

    geo = df["geo_ok"].str.strip()
    bad = geo == "False"
    unver = ~geo.isin(["True", "False"])
    if bad.any():
        log.append(f"[{label}] dropped {int(bad.sum())} visit(s) whose VPN exit check failed (geo_ok=False)")
    if unver.any():
        if allow_unverified:
            log.append(f"[{label}] KEPT {int(unver.sum())} visit(s) with an unverified exit (--allow-unverified)")
        else:
            log.append(f"[{label}] dropped {int(unver.sum())} visit(s) with an unverified exit "
                       f"(geo_ok was not True; use --allow-unverified only for tests)")
    keep = ~bad & (~unver | allow_unverified)
    df = df[keep]

    df = df.sort_values("timestamp")
    dup = df.duplicated(["company", "region", "round_id"], keep="last")
    if dup.any():
        log.append(f"[{label}] {int(dup.sum())} older duplicate row(s) replaced by a newer retry")
    df = df[~dup].copy()

    for c in NUM_COLS:
        df[c] = pd.to_numeric(df.get(c, ""), errors="coerce")
    for c in BOOL_COLS:
        df[c] = to_float_bool(df.get(c, pd.Series("", index=df.index)))

    df["visit_ok"] = df["outcome"].isin(VALID_OUTCOMES)
    bad_outcome = df.loc[~df["visit_ok"], "outcome"].str.replace(r":.*", "", regex=True).value_counts()
    if len(bad_outcome):
        log.append(f"[{label}] excluded unusable visits: " + ", ".join(f"{k or '(blank)'} x{v}" for k, v in bad_outcome.items()))

    path = df["reject_path"].str.strip()
    has_mech = (df["banner_pre"] == 1.0) | (path != "")
    df["has_mechanism"] = has_mech.astype(float)
    df["reject_first_screen"] = np.where(has_mech, (path == "first screen").astype(float), np.nan)
    done = df["reject_done"] == 1.0
    df["reject_clicks_v"] = df["reject_clicks"].where(done)
    for c in ["pre_tracking_domains", "reload_tracking_domains", "pre_third_party_domains",
              "reload_third_party_domains", "tracking_domains_reduction_pct",
              "third_party_domains_change"]:
        df[c + "_v"] = df[c].where(done)
    df["reduction_v"] = (df["pre_tracking_domains"] - df["reload_tracking_domains"]).where(done)
    df["persists_v"] = (df["reload_tracking_domains"] >= persist_thr).astype(float).where(done & df["reload_tracking_domains"].notna())
    df["choice_not_kept_v"] = df["banner_after_reload"].where(done)
    log.append(f"[{label}] {len(df)} visit(s) loaded from {n0} row(s)")
    return df


def majority(s):
    s = s.dropna()
    if s.empty:
        return np.nan
    m = s.mean()
    return 1.0 if m > 0.5 else 0.0 if m < 0.5 else np.nan


def aggregate(v, persist_thr=1):
    """One row per (company, region): median of counts, majority of yes/no across valid rounds."""
    rows = []
    for (company, region), g in v[v["visit_ok"]].groupby(["company", "region"]):
        r = dict(company=company, region=region, n_rounds=len(g))
        r["has_mechanism"] = majority(g["has_mechanism"])
        r["banner_pre"] = majority(g["banner_pre"])
        r["reject_done"] = majority(g["reject_done"])
        r["reject_first_screen"] = majority(g["reject_first_screen"])
        rej = r["reject_done"] == 1.0
        gd = g[g["reject_done"] == 1.0] if rej else g.iloc[0:0]
        r["pre_tracking_domains"] = g["pre_tracking_domains"].median()
        r["pre_third_party_domains"] = g["pre_third_party_domains"].median()
        for name, col in [("reject_clicks", "reject_clicks_v"), ("reload_tracking_domains", "reload_tracking_domains_v"),
                          ("reduction", "reduction_v"), ("reduction_pct", "tracking_domains_reduction_pct_v"),
                          ("third_party_domains_change", "third_party_domains_change_v"),
                          ("reload_third_party_domains", "reload_third_party_domains_v")]:
            r[name] = gd[col].median() if len(gd) else np.nan
        r["choice_not_kept"] = majority(gd["choice_not_kept_v"]) if len(gd) else np.nan
        rt = r["reload_tracking_domains"]
        r["persists"] = (1.0 if rt >= persist_thr else 0.0) if pd.notna(rt) else np.nan
        pre = r["pre_tracking_domains"]
        if r["has_mechanism"] == 0.0:
            cat = "no mechanism seen"
        elif not rej:
            cat = "no reject possible"
        elif pd.isna(pre) or pd.isna(rt):
            cat = None
        elif pre == 0:
            cat = "no tracking before"
        elif rt == 0:
            cat = "clean"
        elif rt < pre:
            cat = "partial"
        else:
            cat = "ineffective"
        r["category"] = cat
        rows.append(r)
    return pd.DataFrame(rows)


def load_prescreen(files, overrides, log):
    def one(paths):
        d = pd.concat([read_csv(p) for p in paths], ignore_index=True)
        d["company"] = d["company"].str.strip()
        d["region"] = d["region"].str.strip().str.upper()
        return d
    d = one(files)
    if overrides:
        o = one(overrides)
        d = d[~d["region"].isin(set(o["region"]))]
        d = pd.concat([d, o], ignore_index=True)
        log.append(f"[prescreen] regions {sorted(set(o['region']))} taken only from {', '.join(overrides)}")
    d = d.sort_values("timestamp").drop_duplicates(["company", "region"], keep="last")
    for r, g in d.groupby("region"):
        days = g["timestamp"].str[:10]
        log.append(f"[prescreen] {r}: {len(g)} site(s), dated {days.min()} to {days.max()}")
    num = lambda c: pd.to_numeric(d.get(c, ""), errors="coerce")
    d["accept_minus_reject_clicks"] = num("accept_clicks_est") - num("reject_clicks_est")
    d["area_ratio_num"] = num("area_ratio")
    return d[["company", "region", "accept_minus_reject_clicks", "area_ratio_num"]].rename(
        columns={"area_ratio_num": "area_ratio"})


# ---------------------------------------------------------------- statistics --
def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def boot_ci(stat_fn, n, B=2000):
    rng = np.random.default_rng(SEED)
    vals = [stat_fn(rng.integers(0, n, n)) for _ in range(B)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def cochran_q(M, B=10000):
    M = np.asarray(M, float)
    n, k = M.shape
    C = M.sum(0)
    T = M.sum()
    R = M.sum(1)
    den = k * T - (R ** 2).sum()
    if den == 0:
        return dict(stat=np.nan, p=1.0, p_asym=1.0, note="no site differs between regions")
    q = (k - 1) * (k * (C ** 2).sum() - T ** 2) / den
    rng = np.random.default_rng(SEED)
    idx = rng.random((B, n, k)).argsort(axis=2)
    Cp = np.take_along_axis(np.broadcast_to(M, (B, n, k)), idx, axis=2).sum(1)
    qp = (k - 1) * (k * (Cp ** 2).sum(1) - T ** 2) / den
    p = (1 + int((qp >= q - 1e-9).sum())) / (B + 1)
    return dict(stat=float(q), p=float(p), p_asym=float(stats.chi2.sf(q, k - 1)), note="permutation p-value")


def friedman(M):
    M = np.asarray(M, float)
    n, k = M.shape
    if np.all(M == M[:, :1]):
        return dict(stat=0.0, p=1.0, w=0.0, note="all values identical")
    res = stats.friedmanchisquare(*[M[:, j] for j in range(k)])
    return dict(stat=float(res.statistic), p=float(res.pvalue), w=float(res.statistic / (n * (k - 1))),
                note="approximate p-value (be careful with n<10)" if n < 10 else "")


def mcnemar(a, b):
    a, b = np.asarray(a), np.asarray(b)
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    p = 1.0 if n10 + n01 == 0 else float(stats.binomtest(min(n10, n01), n10 + n01, 0.5).pvalue)
    diff = float(a.mean() - b.mean())
    lo, hi = boot_ci(lambda i: a[i].mean() - b[i].mean(), len(a))
    return dict(n_a_only=n10, n_b_only=n01, p=p, diff=diff, lo=lo, hi=hi)


def wilcoxon_pair(x, y):
    d = np.asarray(x, float) - np.asarray(y, float)
    nz = d[d != 0]
    if len(nz) == 0:
        p, stat, r = 1.0, 0.0, 0.0
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = stats.wilcoxon(nz)
        p, stat = float(res.pvalue), float(res.statistic)
        ranks = stats.rankdata(np.abs(nz))
        r = float((ranks[nz > 0].sum() - ranks[nz < 0].sum()) / ranks.sum())
    lo, hi = boot_ci(lambda i: np.median(d[i]), len(d))
    note = "fewer than 6 non-tied pairs: p<0.05 is impossible" if len(nz) < 6 else ""
    return dict(n_nonzero=int(len(nz)), stat=stat, p=p, r=r, med=float(np.median(d)), lo=lo, hi=hi, note=note)


# ------------------------------------------------------------- test runners --
def wide(agg, var, regions):
    w = agg.pivot(index="company", columns="region", values=var)
    for r in regions:
        if r not in w.columns:
            w[r] = np.nan
    return w[regions]


def run_measure(agg, var, kind, rq, title, regions, tests, lines):
    w = wide(agg, var, regions).dropna()
    n = len(w)
    lines.append(f"\n{title}  [{rq}]")
    if n < 5 or len(regions) < 3:
        lines.append(f"  Only {n} site(s) have this measure in all regions - too few to test.")
        return
    M = w.to_numpy(float)
    if kind == "binary":
        om = cochran_q(M)
        desc = ", ".join(f"{LABEL[r]} {int(w[r].sum())}/{n}" for r in regions)
        lines.append(f"  Yes in: {desc}  (n = {n} sites)")
        lines.append(f"  Overall (Cochran's Q = {fn(om['stat'])}, permutation p = {fp(om['p'])}): {verdict(om['p'])}")
        tests.append(dict(rq=rq, variable=var, test="Cochran's Q", comparison="all regions", planned="overall",
                          n=n, statistic=om["stat"], p_raw=om["p"], p_holm=np.nan, effect_name="", effect=np.nan,
                          ci_low=np.nan, ci_high=np.nan, note=om["note"]))
    else:
        om = friedman(M)
        desc = ", ".join(f"{LABEL[r]} {w[r].median():.1f}" for r in regions)
        lines.append(f"  Median in: {desc}  (n = {n} sites)")
        lines.append(f"  Overall (Friedman chi2 = {fn(om['stat'])}, p = {fp(om['p'])}, Kendall's W = {fn(om['w'])}): {verdict(om['p'])}")
        tests.append(dict(rq=rq, variable=var, test="Friedman", comparison="all regions", planned="overall",
                          n=n, statistic=om["stat"], p_raw=om["p"], p_holm=np.nan, effect_name="Kendall W",
                          effect=om["w"], ci_low=np.nan, ci_high=np.nan, note=om["note"]))

    def pair(a, b):
        if kind == "binary":
            t = mcnemar(w[a].to_numpy(), w[b].to_numpy())
            return t, dict(test="McNemar (exact)", statistic=np.nan, p=t["p"], effect_name="difference in share",
                           effect=t["diff"], lo=t["lo"], hi=t["hi"], note="")
        t = wilcoxon_pair(w[a].to_numpy(), w[b].to_numpy())
        return t, dict(test="Wilcoxon signed-rank", statistic=t["stat"], p=t["p"], effect_name="rank-biserial r",
                       effect=t["r"], lo=t["lo"], hi=t["hi"], note=t["note"])

    planned = [(a, b) for a, b in PLANNED if a in regions and b in regions]
    others = [(a, b) for a, b in itertools.combinations(regions, 2)
              if (a, b) not in planned and (b, a) not in planned]
    res = [(a, b, True) + pair(a, b) for a, b in planned] + [(a, b, False) + pair(a, b) for a, b in others]
    adj = dict(zip([(a, b) for a, b, pl, _, _ in res if pl], holm([r[4]["p"] for r in res if r[2]]))) if planned else {}
    for a, b, pl, raw, rec in res:
        ph = adj.get((a, b), np.nan)
        pv = ph if pl else rec["p"]
        if kind == "binary":
            detail = (f"{a}-only {raw['n_a_only']}, {b}-only {raw['n_b_only']}; share difference "
                      f"{raw['diff']:+.2f} [{raw['lo']:+.2f}, {raw['hi']:+.2f}]")
        else:
            detail = (f"median difference {raw['med']:+.2f} [{raw['lo']:+.2f}, {raw['hi']:+.2f}], "
                      f"r = {raw['r']:+.2f}")
        tag = "PLANNED" if pl else "exploratory"
        padj = f", Holm-adjusted p = {fp(ph)}" if pl else " (not corrected)"
        lines.append(f"  {tag:11} {a} vs {b}: {detail}; {rec['test']} p = {fp(rec['p'])}{padj} -> {verdict(pv)}"
                     + (f"  [{rec['note']}]" if rec["note"] else ""))
        tests.append(dict(rq=rq, variable=var, test=rec["test"], comparison=f"{a} vs {b}",
                          planned="planned" if pl else "exploratory", n=n, statistic=rec["statistic"],
                          p_raw=rec["p"], p_holm=ph, effect_name=rec["effect_name"], effect=rec["effect"],
                          ci_low=rec["lo"], ci_high=rec["hi"], note=rec["note"]))


def within_region(agg, regions, tests, lines):
    lines.append("\nRQ3a  Does rejecting reduce tracking inside each region? (before vs after the reject choice, same page)")
    for var_pre, var_post, name in [("pre_tracking_domains", "reload_tracking_domains", "tracking domains"),
                                    ("pre_third_party_domains", "reload_third_party_domains", "third-party domains (no tracker list needed)")]:
        sub = []
        for r in regions:
            g = agg[(agg["region"] == r)][["company", var_pre, var_post]].dropna()
            if len(g) < 5:
                lines.append(f"  {name}, {LABEL[r]}: only {len(g)} site(s) - too few to test.")
                continue
            t = wilcoxon_pair(g[var_pre].to_numpy(), g[var_post].to_numpy())
            sub.append((r, g, t))
        if not sub:
            continue
        adj = holm([t["p"] for _, _, t in sub])
        for (r, g, t), pa in zip(sub, adj):
            lines.append(f"  {name}, {LABEL[r]}: median before {g[var_pre].median():.1f} -> after {g[var_post].median():.1f} "
                         f"(n = {len(g)}); median change {t['med']:+.1f} [{t['lo']:+.1f}, {t['hi']:+.1f}] before-minus-after; "
                         f"Wilcoxon p = {fp(t['p'])}, Holm-adjusted p = {fp(pa)} -> {verdict(pa)}"
                         + (f"  [{t['note']}]" if t["note"] else ""))
            tests.append(dict(rq="RQ3a", variable=f"{var_pre} vs {var_post}", test="Wilcoxon signed-rank",
                              comparison=f"before vs after, {r}", planned="planned", n=len(g), statistic=t["stat"],
                              p_raw=t["p"], p_holm=pa, effect_name="rank-biserial r", effect=t["r"],
                              ci_low=t["lo"], ci_high=t["hi"], note=t["note"]))


def exploratory_association(agg, regions, lines):
    lines.append("\nRQ5 (exploratory only)  Do harder-to-reject banners go with less effective rejection? "
                 "(Spearman correlation per region: clicks needed to reject vs tracking domains removed)")
    for r in regions:
        g = agg[agg["region"] == r][["reject_clicks", "reduction"]].dropna()
        if len(g) < 8 or g["reject_clicks"].nunique() < 2 or g["reduction"].nunique() < 2:
            lines.append(f"  {LABEL[r]}: n = {len(g)} - too few or too uniform to correlate.")
            continue
        rho, p = stats.spearmanr(g["reject_clicks"], g["reduction"])
        lines.append(f"  {LABEL[r]}: rho = {rho:+.2f}, p = {fp(p)} (n = {len(g)}) - a pattern to describe, not a finding")


# ----------------------------------------------------------- method checks --
def agree_table(df, a, b, vars_binary, vars_count, label):
    """Compare two measurements of the same sites (df has columns var__a, var__b)."""
    rows, lines = [], []
    for v in vars_binary:
        g = df[[f"{v}__{a}", f"{v}__{b}"]].dropna()
        if len(g) < 5:
            continue
        x, y = g.iloc[:, 0].to_numpy(), g.iloc[:, 1].to_numpy()
        agree = float((x == y).mean())
        m = mcnemar(x, y)
        rows.append(dict(comparison=label, variable=v, n=len(g), agreement=agree, spearman=np.nan, p=m["p"],
                         detail=f"{a}-only {m['n_a_only']}, {b}-only {m['n_b_only']}"))
        lines.append(f"  {v}: same answer at {int(round(agree * len(g)))}/{len(g)} sites ({agree:.0%}); "
                     f"{a}-only {m['n_a_only']}, {b}-only {m['n_b_only']}, McNemar p = {fp(m['p'])}")
    for v in vars_count:
        g = df[[f"{v}__{a}", f"{v}__{b}"]].dropna()
        if len(g) < 5:
            continue
        x, y = g.iloc[:, 0].to_numpy(), g.iloc[:, 1].to_numpy()
        rho = stats.spearmanr(x, y)[0] if len(set(x)) > 1 and len(set(y)) > 1 else np.nan
        w = wilcoxon_pair(x, y)
        rows.append(dict(comparison=label, variable=v, n=len(g), agreement=np.nan, spearman=rho, p=w["p"],
                         detail=f"median difference {w['med']:+.1f}"))
        lines.append(f"  {v}: Spearman rho = {fn(rho)}, median difference {a}-{b} = {w['med']:+.1f} "
                     f"[{w['lo']:+.1f}, {w['hi']:+.1f}], Wilcoxon p = {fp(w['p'])} (n = {len(g)})")
    return rows, lines


BIN_CHECK = ["has_mechanism", "reject_first_screen", "reject_done", "persists"]
CNT_CHECK = ["reject_clicks", "pre_tracking_domains", "reload_tracking_domains", "reduction"]


def repeatability(v, regions, persist_thr, lines):
    lines.append("\nMETHOD CHECK 1  Repeatability: do two visits to the same site from the same region agree?")
    rows = []
    rounds = sorted(v["round_id"].unique())
    if len(rounds) < 2:
        lines.append("  Only one round loaded - repeatability cannot be measured (say so in the limitations).")
        return rows
    vv = v[v["visit_ok"]].copy()
    vv["reject_done_b"] = vv["reject_done"]
    for r in regions:
        agg_pairs = []
        for ra, rb in itertools.combinations(rounds, 2):
            A = vv[(vv["region"] == r) & (vv["round_id"] == ra)].set_index("company")
            B = vv[(vv["region"] == r) & (vv["round_id"] == rb)].set_index("company")
            common = A.index.intersection(B.index)
            if len(common) < 5:
                continue
            out = {"pair": f"{ra}/{rb}", "n": len(common)}
            for var, col in [("reject_first_screen", "reject_first_screen"), ("reject_done", "reject_done_b"),
                             ("persists", "persists_v")]:
                x, y = A.loc[common, col], B.loc[common, col]
                ok = x.notna() & y.notna()
                out[f"{var}_agree"] = float((x[ok] == y[ok]).mean()) if ok.sum() >= 5 else np.nan
            for var, col in [("pre_tracking_domains", "pre_tracking_domains"),
                             ("reload_tracking_domains", "reload_tracking_domains_v")]:
                x, y = A.loc[common, col], B.loc[common, col]
                ok = x.notna() & y.notna()
                out[f"{var}_rho"] = (stats.spearmanr(x[ok], y[ok])[0]
                                     if ok.sum() >= 5 and x[ok].nunique() > 1 and y[ok].nunique() > 1 else np.nan)
            agg_pairs.append(out)
        if not agg_pairs:
            continue
        d = pd.DataFrame(agg_pairs)
        rows.append(dict(region=r, pairs=len(d), **{c: float(d[c].mean()) for c in d.columns if c.endswith(("_agree", "_rho"))}))
        lines.append(f"  {LABEL[r]} ({len(d)} round pair(s), avg): "
                     f"first-screen reject agrees {fn(d['reject_first_screen_agree'].mean(), 2)}, "
                     f"reject completed agrees {fn(d['reject_done_agree'].mean(), 2)}, "
                     f"'tracking persists' agrees {fn(d['persists_agree'].mean(), 2)}, "
                     f"rank correlation of tracking domains before {fn(d['pre_tracking_domains_rho'].mean(), 2)}, "
                     f"after {fn(d['reload_tracking_domains_rho'].mean(), 2)}")
    lines.append("  Reading it: agreement near 1.00 / correlation near 1.00 means a single visit is a stable measure.")
    return rows


def control_check(agg_main, agg_ctl, lines):
    lines.append("\nMETHOD CHECK 2  Does the VPN reproduce what a real Swiss connection sees? (CH direct vs CH via VPN, same sites)")
    d = agg_main[agg_main["region"] == "CH"].set_index("company")
    c = agg_ctl[agg_ctl["region"] == "CH"].set_index("company")
    common = d.index.intersection(c.index)
    if len(common) < 5:
        lines.append(f"  Only {len(common)} site(s) in common - cannot compare.")
        return []
    df = pd.DataFrame(index=common)
    for v in BIN_CHECK + CNT_CHECK:
        df[f"{v}__direct"] = d.loc[common, v]
        df[f"{v}__vpn"] = c.loc[common, v]
    rows, ls = agree_table(df, "direct", "vpn", BIN_CHECK, CNT_CHECK, "CH direct vs CH VPN")
    lines.append(f"  {len(common)} sites measured both ways.")
    lines.extend(ls)
    lines.append("  Reading it: high agreement and no significant difference supports using VPN exits for DE/HK/US. "
                 "A clear disagreement means comparisons involving Switzerland (especially CH vs DE) are less certain.")
    return rows


# ------------------------------------------------------------------- plots --
def style():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True,
                         "figure.dpi": 100, "savefig.dpi": 200})


def fig_slope(agg, var, regions, title, ylabel, path):
    w = wide(agg, var, regions).dropna()
    if len(w) < 3:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    x = np.arange(len(regions))
    for _, row in w.iterrows():
        ax.plot(x, row.to_numpy(float), color="#999999", alpha=0.45, lw=1)
    ax.plot(x, w.median().to_numpy(float), color="#0072B2", lw=3, marker="o", label=f"median (n = {len(w)} sites)")
    ax.set_xticks(x, [LABEL[r] for r in regions])
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=11)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_before_after(agg, regions, path):
    fig, axes = plt.subplots(1, len(regions), figsize=(3.1 * len(regions), 4.3), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, r in zip(axes, regions):
        g = agg[agg["region"] == r][["pre_tracking_domains", "reload_tracking_domains"]].dropna()
        for _, row in g.iterrows():
            b, a = row.iloc[0], row.iloc[1]
            col = "#009E73" if a < b else "#D55E00" if a > b else "#999999"
            ax.plot([0, 1], [b, a], color=col, alpha=0.65, lw=1.2)
        ax.set_xticks([0, 1], ["before", "after reject"])
        ax.set_xlim(-0.2, 1.2)
        ax.set_title(f"{LABEL[r]} (n = {len(g)})", fontsize=10)
    axes[0].set_ylabel("tracking domains contacted")
    handles = [Patch(color="#009E73", label="fewer after reject"), Patch(color="#999999", label="unchanged"),
               Patch(color="#D55E00", label="more after reject")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Tracking before vs after rejecting (each line is one site)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)


def fig_heatmap(agg, regions, path):
    cat = agg.pivot(index="company", columns="region", values="category").reindex(columns=regions)
    cat = cat.dropna(how="all")
    if cat.empty:
        return
    order = (cat == "clean").sum(axis=1).sort_values(ascending=False).index
    cat = cat.loc[order]
    code = {c: i for i, c in enumerate(CATS)}
    mat = np.full(cat.shape, np.nan)
    for i in range(cat.shape[0]):
        for j in range(cat.shape[1]):
            val = cat.iat[i, j]
            if isinstance(val, str):
                mat[i, j] = code[val]
    cmap = matplotlib.colors.ListedColormap([CAT_COLOR[c] for c in CATS])
    cmap.set_bad("white")
    fig, ax = plt.subplots(figsize=(6.8, max(3.5, 0.27 * len(cat) + 1.8)))
    ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, vmin=-0.5, vmax=len(CATS) - 0.5, aspect="auto")
    ax.set_xticks(range(len(regions)), [LABEL[r] for r in regions])
    ax.set_yticks(range(len(cat)), list(cat.index), fontsize=8)
    ax.set_xticks(np.arange(-0.5, len(regions)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(cat)), minor=True)
    ax.grid(which="minor", color="white", lw=1.5)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("What happened after rejecting, per site and region", loc="left", fontsize=11)
    used = [c for c in CATS if (cat == c).any().any()]
    ax.legend(handles=[Patch(color=CAT_COLOR[c], label=c) for c in used], loc="upper left",
              bbox_to_anchor=(1.01, 1), frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_rates(agg, regions, path):
    items = [("reject_first_screen", "Reject on the first screen"), ("persists", "Tracking persists after reject")]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.0), sharey=True)
    for ax, (var, title) in zip(axes, items):
        for i, r in enumerate(regions):
            s = agg[agg["region"] == r][var].dropna()
            if len(s) == 0:
                continue
            k, n = int(s.sum()), len(s)
            ci = stats.binomtest(k, n).proportion_ci(method="wilson")
            ax.bar(i, k / n, color="#0072B2", width=0.6)
            ax.errorbar(i, k / n, yerr=[[k / n - ci.low], [ci.high - k / n]], color="black", capsize=4, lw=1.2)
            ax.text(i, min(ci.high + 0.03, 1.02), f"{k}/{n}", ha="center", fontsize=9)
        ax.set_xticks(range(len(regions)), [LABEL[r] for r in regions])
        ax.set_ylim(0, 1.12)
        ax.set_title(title, loc="left", fontsize=10)
    axes[0].set_ylabel("share of sites (95% CI)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------- misc modes --
def make_template(v, outdir):
    last = v[v["visit_ok"]].sort_values("timestamp").drop_duplicates(["company", "region"], keep="last")
    last = last[last["has_mechanism"] == 1.0]
    rows = []
    for _, r in last.sort_values(["company", "region"]).iterrows():
        first = r["screenshots"].split(";")[0] if r["screenshots"] else ""
        rows.append(dict(company=r["company"], region=r["region"], screenshot=first,
                         pre_ticked="", confirmshaming="", accept_more_prominent="", notes=""))
    p = outdir / "coding_template.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    print(f"Wrote {p} ({len(rows)} site/region rows). Fill the three columns from the screenshots.")
    print(CODEBOOK)


def kappa_mode(f1, f2):
    a, b = pd.read_csv(f1, dtype=str, keep_default_na=False), pd.read_csv(f2, dtype=str, keep_default_na=False)
    for d in (a, b):
        d["region"] = d["region"].str.upper().str.strip()
    m = a.merge(b, on=["company", "region"], suffixes=("_1", "_2"))
    print(f"{len(m)} site/region rows coded in both passes\n")
    print(f"{'column':26}{'n':>5}{'agreement':>11}{'kappa':>8}")
    for c in CODING_COLS:
        if f"{c}_1" not in m:
            continue
        x, y = pd.to_numeric(m[f"{c}_1"], errors="coerce"), pd.to_numeric(m[f"{c}_2"], errors="coerce")
        ok = x.notna() & y.notna()
        if ok.sum() < 5:
            print(f"{c:26}{int(ok.sum()):>5}   too few")
            continue
        x, y = x[ok].astype(int), y[ok].astype(int)
        po = float((x == y).mean())
        pe = float(x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean()))
        k = np.nan if pe == 1 else (po - pe) / (1 - pe)
        print(f"{c:26}{int(ok.sum()):>5}{po:>11.2f}{fn(k):>8}")
    print("\nRough guide: kappa 0.6-0.8 substantial agreement, above 0.8 almost perfect. "
          "kappa is undefined if one answer never varies.")


# --------------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", nargs="+", help="main experiment CSV files (one per round)")
    ap.add_argument("--control", nargs="*", default=[], help="Swiss VPN control CSV(s) (CH via VPN)")
    ap.add_argument("--repeat", nargs="*", default=[], help="extra repeat CSV(s) used only for the repeatability check")
    ap.add_argument("--shortlist", help="text file of company names to keep (your final sites)")
    ap.add_argument("--prescreen", nargs="*", default=None,
                    help="pre-screen results CSV(s) for click asymmetry / size ratio (default: results.csv if it exists)")
    ap.add_argument("--no-prescreen", action="store_true", help="do not use pre-screen data")
    ap.add_argument("--prescreen-override", nargs="*", default=[],
                    help="(rarely needed) pre-screen file(s) replacing every row of the regions they contain")
    ap.add_argument("--coding", help="manual banner coding CSV (see --make-coding-template)")
    ap.add_argument("--make-coding-template", action="store_true")
    ap.add_argument("--kappa", nargs=2, metavar=("FIRST", "SECOND"), help="compare two coding passes")
    ap.add_argument("--regions", nargs="+", default=REGIONS)
    ap.add_argument("--persist-threshold", type=int, default=1,
                    help="tracking domains still contacted after reject that count as 'persists' (default 1)")
    ap.add_argument("--allow-unverified", action="store_true", help="keep visits whose exit was not verified (tests only)")
    ap.add_argument("--outdir", default="analysis")
    args = ap.parse_args()

    if args.kappa:
        kappa_mode(*args.kappa)
        return
    if not args.rounds:
        sys.exit("Give the experiment files with --rounds, e.g. --rounds exp_r1.csv exp_r2.csv exp_r3.csv")
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    regions = [r.upper() for r in args.regions]
    log = []

    main_df = pd.concat([read_csv(p) for p in args.rounds], ignore_index=True)
    v = clean_visits(main_df, "main", log, args.allow_unverified, args.persist_threshold)
    if args.shortlist:
        keep = {l.strip().lower() for l in open(args.shortlist, encoding="utf-8") if l.strip() and not l.startswith("#")}
        n_before = v["company"].nunique()
        v = v[v["company"].str.lower().isin(keep)]
        log.append(f"[main] restricted to {v['company'].nunique()} of {n_before} sites by --shortlist")
    v = v[v["region"].isin(regions)]
    if v.empty:
        sys.exit("No usable visits after filtering (check geo_ok, --regions and --shortlist).")

    if args.make_coding_template:
        make_template(v, outdir)
        return

    agg = aggregate(v, args.persist_threshold)
    prescreen_vars = []
    if args.no_prescreen:
        args.prescreen = []
    elif args.prescreen is None:
        if Path("results.csv").exists():
            args.prescreen = ["results.csv"]
            log.append("[prescreen] using results.csv found in this folder (use --no-prescreen to skip)")
        else:
            args.prescreen = []
            log.append("[prescreen] no results.csv in this folder: click-asymmetry and button-size measures skipped")
    if args.prescreen:
        ps = load_prescreen(args.prescreen, args.prescreen_override, log)
        agg = agg.merge(ps, on=["company", "region"], how="left")
        prescreen_vars = [("accept_minus_reject_clicks", "count", "extra clicks needed to accept less than to reject (accept clicks - reject clicks; pre-screen estimate)"),
                          ("area_ratio", "count", "accept button area / reject button area (pre-screen; above 1 = accept is bigger)")]
    coding_vars = []
    if args.coding:
        cd = pd.read_csv(args.coding, dtype=str, keep_default_na=False)
        cd["region"] = cd["region"].str.upper().str.strip()
        for c in CODING_COLS:
            if c in cd:
                cd[c] = pd.to_numeric(cd[c], errors="coerce")
        cols = ["company", "region"] + [c for c in CODING_COLS if c in cd]
        agg = agg.merge(cd[cols], on=["company", "region"], how="left")
        coding_vars = [(c, "binary", f"manually coded: {c.replace('_', ' ')}") for c in CODING_COLS if c in cd and agg[c].notna().sum() >= 5]
    agg.to_csv(outdir / "site_region.csv", index=False)
    v.to_csv(outdir / "visits_clean.csv", index=False)

    sites = sorted(agg["company"].unique())
    lines = []
    lines.append("CONSENT-BANNER EXPERIMENT - RESULTS SUMMARY")
    lines.append("=" * 60)
    lines.append(f"Sites in the data: {len(sites)}; regions: {', '.join(LABEL[r] for r in regions)}; "
                 f"rounds loaded: {v['round_id'].nunique()} ({', '.join(sorted(v['round_id'].unique()))})")
    lines.append("Across-region tests use only sites measured in ALL regions for that measure (n is shown each time).")
    lines.append("Wording: 'consistent with a difference' = adjusted p < 0.05; otherwise 'no detectable difference at this sample size'")
    lines.append("(not 'no difference'). Tracking counts use a partial tracker list and are an undercount.")
    lines.append("Pair differences are FIRST region minus SECOND (e.g. 'DE vs US' = DE minus US). Square brackets are 95% bootstrap intervals.")
    lines.append("Planned pairs (DE vs US, CH vs DE, HK vs US) are Holm-corrected within each measure; exploratory pairs are not.")

    # descriptives
    desc = []
    for r in regions:
        g = agg[agg["region"] == r]
        if g.empty:
            continue
        cats = g["category"].value_counts()
        desc.append(dict(region=LABEL[r], sites=len(g),
                         consent_mechanism_seen=g["has_mechanism"].mean(),
                         reject_on_first_screen=g["reject_first_screen"].mean(),
                         median_clicks_to_reject=g["reject_clicks"].median(),
                         reject_completed=g["reject_done"].mean(),
                         median_tracking_before=g["pre_tracking_domains"].median(),
                         median_tracking_after=g["reload_tracking_domains"].median(),
                         tracking_persists=g["persists"].mean(),
                         choice_not_kept_after_reload=g["choice_not_kept"].mean(),
                         **{f"n_{c}": int(cats.get(c, 0)) for c in CATS[:5]}))
    dd = pd.DataFrame(desc)
    dd.to_csv(outdir / "descriptives.csv", index=False)
    lines.append("\nDESCRIPTIVES (per region, one value per site)")
    lines.append(dd.round(2).to_string(index=False))

    tests = []
    lines.append("\n" + "-" * 60 + "\nRQ2  Does banner design differ by region?")
    run_measure(agg, "reject_first_screen", "binary", "RQ2", "Reject button on the first screen (yes/no)", regions, tests, lines)
    run_measure(agg, "reject_clicks", "count", "RQ2", "Clicks needed to reject", regions, tests, lines)
    for var, kind, title in prescreen_vars + coding_vars:
        run_measure(agg, var, kind, "RQ2", title, regions, tests, lines)

    lines.append("\n" + "-" * 60 + "\nRQ3  Does rejecting reduce tracking, and does the reduction differ by region?")
    within_region(agg, regions, tests, lines)
    run_measure(agg, "reduction", "count", "RQ3", "Tracking domains removed by rejecting (before minus after)", regions, tests, lines)
    run_measure(agg, "reduction_pct", "count", "RQ3", "Share of tracking domains removed (%)", regions, tests, lines)
    run_measure(agg, "third_party_domains_change", "count", "RQ3", "Change in third-party domains after reject (after minus before; robustness check without the tracker list)", regions, tests, lines)

    lines.append("\n" + "-" * 60 + "\nRQ4  Tracking before any choice, and does tracking persist after reject?")
    run_measure(agg, "pre_tracking_domains", "count", "RQ4", "Tracking domains contacted before any choice", regions, tests, lines)
    run_measure(agg, "pre_third_party_domains", "count", "RQ4", "Third-party domains contacted before any choice (robustness check)", regions, tests, lines)
    run_measure(agg, "persists", "binary", "RQ4", f"Tracking persists after reject (>= {args.persist_threshold} tracking domain still contacted)", regions, tests, lines)
    ck = [(r, agg[agg['region'] == r]['choice_not_kept'].dropna()) for r in regions]
    lines.append("\nBanner shown again after reload (choice may not have been kept): " +
                 ", ".join(f"{LABEL[r]} {int(s.sum())}/{len(s)}" for r, s in ck if len(s)))

    lines.append("\n" + "-" * 60)
    exploratory_association(agg, regions, lines)

    lines.append("\n" + "-" * 60 + "\nCHECKS OF THE METHOD")
    rep_v = v
    if args.repeat:
        rep = clean_visits(pd.concat([read_csv(p) for p in args.repeat], ignore_index=True), "repeat", log,
                           args.allow_unverified, args.persist_threshold)
        rep = rep[rep["company"].isin(set(v["company"]))]
        rep_v = pd.concat([v, rep], ignore_index=True)
    rep_rows = repeatability(rep_v, regions, args.persist_threshold, lines)
    if rep_rows:
        pd.DataFrame(rep_rows).to_csv(outdir / "repeatability.csv", index=False)
    if args.control:
        cv = clean_visits(pd.concat([read_csv(p) for p in args.control], ignore_index=True), "control", log,
                          args.allow_unverified, args.persist_threshold)
        cv = cv[cv["region"] == "CH"]
        if args.shortlist:
            cv = cv[cv["company"].str.lower().isin(keep)]
        ctl_rows = control_check(agg, aggregate(cv, args.persist_threshold), lines)
        if ctl_rows:
            pd.DataFrame(ctl_rows).to_csv(outdir / "ch_control.csv", index=False)
    else:
        lines.append("\nMETHOD CHECK 2  No Swiss VPN control file given (--control) - say in the limitations that "
                     "connection type is not checked.")

    pd.DataFrame(tests).to_csv(outdir / "tests.csv", index=False)

    # data quality
    dq = ["DATA QUALITY"] + log
    dq.append("\nSite/region cells with data (valid visits):")
    cnt = agg.groupby("region")["company"].nunique().reindex(regions).fillna(0).astype(int)
    for r in regions:
        dq.append(f"  {LABEL[r]}: {cnt[r]} of {len(sites)} sites")
    thin = agg[agg["n_rounds"] < v["round_id"].nunique()]
    dq.append(f"\n{len(thin)} site/region cell(s) have fewer valid rounds than the {v['round_id'].nunique()} loaded "
              "(their values rest on fewer visits).")
    nm = agg[agg["has_mechanism"] == 0.0]
    if len(nm):
        dq.append("No banner or opt-out found in the experiment although the pre-screen expected one: " +
                  ", ".join(f"{a} ({b})" for a, b in zip(nm["company"], nm["region"])))
    nr = agg[(agg["has_mechanism"] == 1.0) & (agg["reject_done"] == 0.0)]
    if len(nr):
        dq.append("Banner found but reject path not completed (open the screenshots): " +
                  ", ".join(f"{a} ({b})" for a, b in zip(nr["company"], nr["region"])))
    (outdir / "data_quality.txt").write_text("\n".join(dq) + "\n", encoding="utf-8")

    # figures
    style()
    fig_slope(agg, "pre_tracking_domains", regions, "Tracking before any choice (each line is one site)",
              "tracking domains contacted", outdir / "fig1_tracking_before_choice.png")
    fig_before_after(agg, regions, outdir / "fig2_before_after_reject.png")
    fig_heatmap(agg, regions, outdir / "fig3_outcome_heatmap.png")
    fig_rates(agg, regions, outdir / "fig4_rates.png")

    lines.append("\n" + "-" * 60)
    lines.append("Files written: summary.txt, tests.csv, descriptives.csv, site_region.csv, visits_clean.csv, "
                 "data_quality.txt, repeatability.csv, ch_control.csv (if applicable), fig1-fig4 .png")
    lines.append("Limits to state in the paper: sites that show a banner everywhere; one VPN provider; one California exit; "
                 "data-centre IPs; partial tracker list; behaviour, not legal compliance.")
    text = "\n".join(lines)
    (outdir / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print("\n" + "\n".join(dq))


if __name__ == "__main__":
    main()
