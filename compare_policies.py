"""
Compare the LLM orchestrator with rule-based decision systems (Thesis 2, RQ1).

All choices (thresholds, review bands, disagreement rule, learned fusion) are made
on the TUNING set only. The 700-clip test set is touched only with --final.

Decisions: approve (authentic) / block (fraud) / defer (human review or recapture).

Systems
  A  Base system: fixed weights, threshold 0.5, no deferral
  B  Base system: threshold tuned on the tuning set, no deferral
  C  Base score with a review band + health rule (FAIL -> defer)
     + audio-vs-visual disagreement rule, all tuned on the tuning set
  D  Learned fusion (logistic regression on the 5 detector scores and health
     features) with a review band, tuned on the tuning set
  LLM  Decisions read from llm_orchestrator.py output (one or more files)

Cost (prevalence-normalised, so the 10% real share of the test sample does not
dominate):  cost = p_fake * (C_FA * fakes_approved_rate + C_REV * fakes_deferred_rate)
                 + (1 - p_fake) * (C_FR * reals_blocked_rate + C_REV * reals_deferred_rate)

Usage
  # 1. Tuning only (safe to run any number of times)
  python compare_policies.py --tune mavos_tune_results.csv
  # 2. Final, once, after the protocol is agreed
  python compare_policies.py --tune mavos_tune_results.csv --test mavos_results_health.csv ^
         --llm llm_mavos_results_health_claude-haiku-4-5-20251001.csv --final
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd

AUDIO = ["score_Audio Forensics (ECAPA)", "score_Audio (Mel+CNN)"]
VISUAL = ["score_Facial Biometric (Quality)", "score_Visual (Spatial)", "score_Cross-Modal (Lip-Sync)"]
AGENTS = AUDIO + VISUAL
REVIEW_TARGETS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]


# ---------------------------------------------------------------- data
def load(path):
    d = pd.read_csv(path)
    need = ["filepath", "ground_truth", "final_score", "health_status",
            "n_face_frames", "audio_seconds"] + AGENTS
    miss = [c for c in need if c not in d.columns]
    if miss:
        sys.exit(f"{path} is missing columns {miss}. Score it with the new src/orchestrator.py.")
    d = d.copy()
    d["is_fake"] = d["ground_truth"].str.lower().eq("fake").astype(int)
    for c in AGENTS:  # failed detector (-1) -> neutral 0.5 for the features only
        d[c + "_f"] = d[c].where(d[c] >= 0, 0.5)
    d["audio_mean"] = d[[c + "_f" for c in AUDIO]].mean(axis=1)
    d["visual_mean"] = d[[c + "_f" for c in VISUAL]].mean(axis=1)
    d["gap"] = (d["audio_mean"] - d["visual_mean"]).abs()
    d["health_fail"] = d["health_status"].eq("FAIL").astype(int)
    return d


def features(d):
    X = d[[c + "_f" for c in AGENTS]].copy()
    X["gap"] = d["gap"]
    X["face_frac"] = d["n_face_frames"].clip(0, 20) / 20
    X["audio_s"] = d["audio_seconds"].clip(0, 10) / 10
    X["health_fail"] = d["health_fail"]
    return X.values


# ---------------------------------------------------------------- metrics
def rates(is_fake, dec):
    """dec: array of 'approve' / 'block' / 'defer'."""
    f, r = is_fake == 1, is_fake == 0
    nf, nr = max(f.sum(), 1), max(r.sum(), 1)
    return {
        "fakes_approved": ((dec == "approve") & f).sum() / nf,
        "fakes_blocked": ((dec == "block") & f).sum() / nf,
        "fakes_deferred": ((dec == "defer") & f).sum() / nf,
        "reals_approved": ((dec == "approve") & r).sum() / nr,
        "reals_blocked": ((dec == "block") & r).sum() / nr,
        "reals_deferred": ((dec == "defer") & r).sum() / nr,
        "deferred_all": (dec == "defer").mean(),
    }


def cost(m, C):
    p = C["p_fake"]
    return (p * (C["fa"] * m["fakes_approved"] + C["rev"] * m["fakes_deferred"]) +
            (1 - p) * (C["fr"] * m["reals_blocked"] + C["rev"] * m["reals_deferred"]))


def decide(score, lo, hi, force_defer=None):
    dec = np.where(score >= hi, "block", np.where(score < lo, "approve", "defer"))
    if lo == hi:
        dec = np.where(score >= hi, "block", "approve")
    if force_defer is not None:
        dec = np.where(force_defer, "defer", dec)
    return dec


# ---------------------------------------------------------------- tuning
GRID = np.round(np.arange(0.0, 1.0001, 0.02), 2)


def tune_band(score, is_fake, C, target, force_defer=None, tol=0.03):
    """Best (lo, hi) on the tuning set whose overall deferral is within tol of target."""
    best = None
    for lo in GRID:
        for hi in GRID[GRID >= lo]:
            if target == 0 and lo != hi:
                continue
            dec = decide(score, lo, hi, force_defer)
            m = rates(is_fake, dec)
            if abs(m["deferred_all"] - target) > tol:
                continue
            if C.get("max_fr") is not None:
                # biometric-style operating point: keep wrongly blocked real people under
                # the cap, then approve as few fakes as possible (cost breaks ties)
                if m["reals_blocked"] > C["max_fr"]:
                    continue
                c = m["fakes_approved"] + 1e-3 * cost(m, C)
            else:
                c = cost(m, C)
            if best is None or c < best[0]:
                best = (c, float(lo), float(hi))
    return best


def tune_C(d, C, target):
    best = None
    for gap_thr in [None, 0.4, 0.5, 0.6, 0.7, 0.8]:
        force = d["health_fail"].values == 1
        if gap_thr is not None:
            force = force | (d["gap"].values > gap_thr)
        r = tune_band(d["final_score"].values, d["is_fake"].values, C, target, force)
        if r and (best is None or r[0] < best[0]):
            best = (r[0], r[1], r[2], gap_thr)
    return best


def cv_probs(X, y, seed=0, k=5):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    p = np.zeros(len(y))
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(X, y):
        m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    return p


def fit_lr(X, y):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(max_iter=2000, class_weight="balanced").fit(X, y)


# ---------------------------------------------------------------- stats
def mcnemar(a_err, b_err):
    from scipy.stats import binomtest
    b = int((a_err & ~b_err).sum())
    c = int((~a_err & b_err).sum())
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return b, c, p


def boot_cost_diff(is_fake, dec_a, dec_b, C, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    fi, ri = np.where(is_fake == 1)[0], np.where(is_fake == 0)[0]
    diffs = []
    for _ in range(n):  # stratified resampling keeps both classes present
        idx = np.concatenate([rng.choice(fi, len(fi)), rng.choice(ri, len(ri))])
        diffs.append(cost(rates(is_fake[idx], dec_a[idx]), C) - cost(rates(is_fake[idx], dec_b[idx]), C))
    return np.percentile(diffs, [2.5, 97.5])


# ---------------------------------------------------------------- main
def fmt(m, C):
    return (f"fakes approved {m['fakes_approved']:6.1%}  blocked {m['fakes_blocked']:6.1%}  "
            f"deferred {m['fakes_deferred']:6.1%} | reals blocked {m['reals_blocked']:6.1%}  "
            f"deferred {m['reals_deferred']:6.1%} | all deferred {m['deferred_all']:6.1%} | "
            f"cost {cost(m, C):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", required=True)
    ap.add_argument("--test")
    ap.add_argument("--llm", nargs="*", default=[], help="LLM decision CSV(s) for the TEST set")
    ap.add_argument("--final", action="store_true", help="Evaluate on the test set (do this once).")
    ap.add_argument("--costs", default="10,3,1", help="fake approved, real blocked, review")
    ap.add_argument("--p_fake", type=float, default=0.5)
    ap.add_argument("--max_real_blocked", type=float, default=None,
                    help="e.g. 0.05: choose settings that block at most 5%% of real people and, "
                         "within that, approve the fewest fakes (instead of minimising cost)")
    ap.add_argument("--out", default="policy_comparison")
    a = ap.parse_args()
    fa, fr, rev = map(float, a.costs.split(","))
    C = {"fa": fa, "fr": fr, "rev": rev, "p_fake": a.p_fake, "max_fr": a.max_real_blocked}
    print(f"Costs: fake approved {fa}, real blocked {fr}, review {rev}; p_fake {a.p_fake}")
    if a.max_real_blocked is not None:
        print(f"Objective: fewest fakes approved with at most {a.max_real_blocked:.0%} of real clips blocked")
    else:
        print("Objective: lowest cost")
    print()

    tune = load(a.tune)
    y = tune["is_fake"].values
    print(f"TUNING SET: {len(tune)} clips ({y.sum()} fake, {(1 - y).sum()} real)")

    # learned fusion: cross-validated probabilities on tune for choosing its bands
    Xt = features(tune)
    p_cv = cv_probs(Xt, y)
    try:
        from sklearn.metrics import roc_auc_score
        print(f"  AUC on tuning set: base score {roc_auc_score(y, tune['final_score']):.3f}, "
              f"learned fusion (5-fold CV) {roc_auc_score(y, p_cv):.3f}\n")
    except Exception:
        pass

    print("Reference policies on the tuning set (no detectors used):")
    for nm, dd in [("approve everyone", "approve"), ("block everyone", "block"), ("review everyone", "defer")]:
        print(f"  {nm:<18} {fmt(rates(y, np.array([dd] * len(y))), C)}")
    print("  base system A (0.5)  " + fmt(rates(y, decide(tune['final_score'].values, 0.5, 0.5)), C))
    print()
    chosen = {"costs": C, "A": {"lo": 0.5, "hi": 0.5}}
    rB = tune_band(tune["final_score"].values, y, C, 0.0)
    chosen["B"] = {"lo": rB[1], "hi": rB[2]}
    print(f"B  tuned threshold: {rB[1]:.2f}   " + fmt(rates(y, decide(tune['final_score'].values, rB[1], rB[2])), C))
    chosen["C"], chosen["D"] = {}, {}
    print("\nTuned review bands (tuning set):")
    for t in REVIEW_TARGETS[1:]:
        rc = tune_C(tune, C, t)
        rd = tune_band(p_cv, y, C, t)
        if rc:
            chosen["C"][str(t)] = {"lo": rc[1], "hi": rc[2], "gap": rc[3]}
        if rd:
            chosen["D"][str(t)] = {"lo": rd[1], "hi": rd[2]}
        if rc:
            force = tune["health_fail"].values == 1
            if rc[3] is not None:
                force = force | (tune["gap"].values > rc[3])
            mc = rates(y, decide(tune["final_score"].values, rc[1], rc[2], force))
            print(f"  {t:4.0%} C [{rc[1]:.2f},{rc[2]:.2f}) gap {rc[3]}: {fmt(mc, C)}")
        else:
            print(f"  {t:4.0%} C: no setting meets the constraints")
        if rd:
            md = rates(y, decide(p_cv, rd[1], rd[2]))
            print(f"  {t:4.0%} D [{rd[1]:.2f},{rd[2]:.2f}):            {fmt(md, C)}")
        else:
            print(f"  {t:4.0%} D: no setting meets the constraints")
    json.dump(chosen, open(a.out + "_settings.json", "w"), indent=1)
    print(f"\nAll settings saved to {a.out}_settings.json (fixed before the test set is used).")

    if not a.final:
        print("\nTest set NOT evaluated. Re-run with --test ... --llm ... --final once the protocol is agreed.")
        return
    if not a.test:
        sys.exit("--final needs --test")

    # ------------------------------------------------ final test evaluation
    test = load(a.test)
    yt = test["is_fake"].values
    lr = fit_lr(Xt, y)
    p_test = lr.predict_proba(features(test))[:, 1]
    print("\n" + "=" * 100)
    print(f"TEST SET: {len(test)} clips ({yt.sum()} fake, {(1 - yt).sum()} real)")
    print("=" * 100)
    decs, rows = {}, []

    def add(name, dec):
        decs[name] = dec
        m = rates(yt, dec)
        rows.append({"system": name, **m, "cost": cost(m, C)})
        print(f"{name:<34} {fmt(m, C)}")

    add("A base, threshold 0.5", decide(test["final_score"].values, 0.5, 0.5))
    add(f"B base, threshold {chosen['B']['hi']:.2f}",
        decide(test["final_score"].values, chosen["B"]["lo"], chosen["B"]["hi"]))
    for t, s in chosen["C"].items():
        force = test["health_fail"].values == 1
        if s["gap"] is not None:
            force = force | (test["gap"].values > s["gap"])
        add(f"C rule+band (target {float(t):.0%})", decide(test["final_score"].values, s["lo"], s["hi"], force))
    for t, s in chosen["D"].items():
        add(f"D learned+band (target {float(t):.0%})", decide(p_test, s["lo"], s["hi"]))

    mapping = {"AUTHENTIC": "approve", "FRAUD": "block", "SUSPICIOUS": "defer", "RECAPTURE": "defer"}
    for path in a.llm:
        l = pd.read_csv(path)[["filepath", "final_decision"]]
        mm = test[["filepath"]].merge(l, on="filepath", how="left")
        if mm["final_decision"].isna().any():
            sys.exit(f"{path}: {mm['final_decision'].isna().sum()} test clips have no LLM decision")
        dec = mm["final_decision"].map(mapping).values
        name = "LLM " + path.split("llm_")[-1].replace(".csv", "")[-30:]
        add(name, dec)

        # matched comparison: rules defer exactly as many clips as the LLM did,
        # the clips nearest each system's own tuned threshold (no labels used)
        k = int((dec == "defer").sum())
        print(f"\n  Matched comparison: every rule defers the same {k} clips-count as {name}")
        for rname, score, thr in [("B-matched", test["final_score"].values, chosen["B"]["hi"]),
                                  ("D-matched", p_test, 0.5)]:
            near = np.argsort(np.abs(score - thr))[:k]
            rd = np.where(score >= thr, "block", "approve").astype(object)
            rd[near] = "defer"
            rd = rd.astype(str)
            m = rates(yt, rd)
            print(f"  {rname:<32} {fmt(m, C)}")
            lo_hi = boot_cost_diff(yt, dec, rd, C)
            fa_b, fa_c, fa_p = mcnemar((dec == "approve") & (yt == 1), (rd == "approve") & (yt == 1))
            fr_b, fr_c, fr_p = mcnemar((dec == "block") & (yt == 0), (rd == "block") & (yt == 0))
            print(f"      LLM - {rname} cost difference, 95% CI [{lo_hi[0]:+.3f}, {lo_hi[1]:+.3f}]"
                  f"  ({'LLM better' if lo_hi[1] < 0 else 'LLM worse' if lo_hi[0] > 0 else 'no significant difference'})")
            print(f"      fakes approved only by LLM {fa_b}, only by {rname} {fa_c}, McNemar p={fa_p:.4f}")
            print(f"      reals blocked  only by LLM {fr_b}, only by {rname} {fr_c}, McNemar p={fr_p:.4f}")
            rows.append({"system": f"{rname} (matched to {name})", **m, "cost": cost(m, C)})

    pd.DataFrame(rows).to_csv(a.out + "_test.csv", index=False)
    print(f"\nTest results saved to {a.out}_test.csv")

    # risk-coverage plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for name, score, thr in [("Base score (B)", test["final_score"].values, chosen["B"]["hi"]),
                                 ("Learned fusion (D)", p_test, 0.5)]:
            xs, ys = [], []
            for k in range(0, int(0.6 * len(test)), 5):
                near = np.argsort(np.abs(score - thr))[:k]
                rd = np.where(score >= thr, "block", "approve").astype(object)
                rd[near] = "defer"
                m = rates(yt, rd.astype(str))
                xs.append(m["deferred_all"]); ys.append(cost(m, C))
            ax.plot(xs, ys, label=name)
        for name in [n for n in decs if n.startswith("LLM")]:
            m = rates(yt, decs[name])
            ax.scatter([m["deferred_all"]], [cost(m, C)], marker="*", s=180, label=name, zorder=5)
        ax.set_xlabel("Share of clips sent to review / recapture")
        ax.set_ylabel("Cost per clip (lower is better)")
        ax.set_title("Cost vs review rate on the MAVOS-DD test sample")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(a.out + "_risk_coverage.png", dpi=150)
        print(f"Plot saved to {a.out}_risk_coverage.png")
    except Exception as e:
        print("Plot skipped:", e)


if __name__ == "__main__":
    main()