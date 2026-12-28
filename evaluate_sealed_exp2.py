"""Evaluation of the sealed, label-blind Experiment 2 predictions.

The eye-tracking model was frozen and applied to the unlabelled Experiment 2 recordings
before valid Experiment 2 quiz labels existed (the released labels failed a validity
audit). The predictions are in outputs/sealed_predictions_exp2_eye_model.csv; their
SHA-256 is given in the article. This script evaluates them against corrected labels with
the protocol fixed in advance (Supplement S6):

  0. Integrity    the prediction file must reproduce the registered SHA-256, otherwise
                  the evaluation stops.
  1. Label gate   the corrected labels must show above-chance accuracy (mean proportion
                  correct > .30) and positive consistency across videos (split-half
                  Spearman-Brown reliability > .30). If the gate fails, the labels are
                  reported as unsuitable and no test is run.
  2. Estimand     relative standing among the Experiment 2 viewers of the same video:
                  within-video Pearson r between prediction and proportion correct,
                  Fisher-z averaged across videos with weights n - 3.
  3. Hypotheses   S1: r(100 %) > 0; S2: r(15 s) > 0. One-sided learner-level permutation
                  tests (complete outcome vectors shuffled between learners; 10,000
                  permutations), Holm-adjusted over S1 and S2, alpha = .05.
  4. Uncertainty  95 % learner-cluster and learner x video bootstrap intervals.
  5. Comparison   the sealed estimate is consistent with the development estimate (eye
                  model, new learners and videos, full video) if the two learner x video
                  intervals overlap; a sealed estimate below the development lower bound
                  would indicate optimism. Experiment 2 is a new cohort with incidental
                  learning instructions, but its videos were seen in training
                  (Experiments 1 and 4), so this tests a new cohort, not new videos.
  6. Secondary    the same metrics for 25, 50 and 75 %, and the at-risk (bottom third) AUC.

Usage
  python evaluate_sealed_exp2.py LABELS.tsv [--predictions outputs/sealed_predictions_exp2_eye_model.csv]

LABELS.tsv needs the columns participant_id, stim (1-5, Experiment 2 numbering) and either
proportion_correct or memory_score and total_memory_questions (BBBD format). The results
are printed and written to outputs/sealed_exp2_evaluation.json.
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REGISTERED_SHA256 = "3c02e22bf95a842a3d5c4db2c06302cf69a039274259c02dad92ebfeae65fb83"
EXP2_VIDEOS = {1: "Stars", 2: "LightBulbs", 3: "Immune", 4: "Internet", 5: "BoysGirls"}
DEV_ESTIMATE = {"r": None, "two_way_lo": None, "two_way_hi": None}   # read from outputs/tables if present
N_PERM, N_BOOT, SEED = 10000, 2000, 20261023
HERE = os.path.dirname(os.path.abspath(__file__))


def wcell_r(pred, y, video, w=None):
    """Within-video Pearson r, Fisher-z averaged across videos (weights n - 3); optional
    non-negative row weights (bootstrap multiplicities)."""
    w = np.ones(len(y)) if w is None else w
    num = den = 0.0
    for v in np.unique(video):
        m = (video == v) & (w > 0)
        sw = w[m].sum()
        if sw < 5:
            continue
        x, yy, ww = pred[m], y[m], w[m]
        mx, my = np.average(x, weights=ww), np.average(yy, weights=ww)
        cov = np.sum(ww * (x - mx) * (yy - my))
        vx, vy = np.sum(ww * (x - mx) ** 2), np.sum(ww * (yy - my) ** 2)
        if vx <= 0 or vy <= 0:
            continue
        z = np.arctanh(np.clip(cov / np.sqrt(vx * vy), -0.999, 0.999))
        num += z * (sw - 3)
        den += sw - 3
    return np.tanh(num / den) if den else np.nan


def label_gate(lab):
    W = lab.pivot(index="pid", columns="video", values="y").dropna()
    rng = np.random.default_rng(SEED)
    Z = (W - W.mean()) / W.std()
    rs = []
    for _ in range(1000):
        p = rng.permutation(np.array(W.columns))
        h = len(p) // 2
        rs.append(np.corrcoef(Z[p[:h]].mean(1), Z[p[h:]].mean(1))[0, 1])
    r = float(np.mean(rs))
    sb = 2 * r / (1 + r)
    acc = float(lab["y"].mean())
    return {"mean_proportion_correct": acc, "split_half_spearman_brown": sb,
            "passed": bool(acc > 0.30 and sb > 0.30)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("--predictions", default=os.path.join(HERE, "outputs", "sealed_predictions_exp2_eye_model.csv"))
    a = ap.parse_args()
    h = hashlib.sha256(open(a.predictions, "rb").read()).hexdigest()
    out = {"sha256": h, "sha256_matches_registered": h == REGISTERED_SHA256}
    if h != REGISTERED_SHA256:
        print(json.dumps(out, indent=1))
        sys.exit("Prediction file does not match the registered SHA-256: evaluation aborted.")
    L = pd.read_csv(a.labels, sep="\t", na_values=["n/a"]).rename(columns={"stim_no": "stim"})   # BBBD v1.2 naming
    if "proportion_correct" not in L:
        L["proportion_correct"] = L["memory_score"] / L["total_memory_questions"]
    lab = pd.DataFrame({"pid": "E2-" + L["participant_id"].astype(str), "video": L["stim"].astype(int).map(EXP2_VIDEOS),
                        "y": L["proportion_correct"].astype(float)}).dropna()
    out["label_gate"] = label_gate(lab)
    if not out["label_gate"]["passed"]:
        print(json.dumps(out, indent=1))
        sys.exit("Corrected labels failed the validity gate: no test performed.")
    P = pd.read_csv(a.predictions)
    tw = os.path.join(HERE, "outputs", "tables", "two_way_bootstrap.csv")
    if os.path.exists(tw):
        t = pd.read_csv(tw)
        t = t[(t["dataset"] == "EYE") & (t["scheme"] == "T3") & (t["window"] == "100%")].iloc[0]
        DEV_ESTIMATE.update(r=float(t["r"]), two_way_lo=float(t["two_way_boot_lo"]), two_way_hi=float(t["two_way_boot_hi"]))
    out["development_estimate_T3_100"] = DEV_ESTIMATE
    rng = np.random.default_rng(SEED)
    res, pvals = {}, {}
    for win in ["15s", "25%", "50%", "75%", "100%"]:
        d = P[P["window"] == win].merge(lab, on=["pid", "video"]).reset_index(drop=True)
        pred, y, vid, pid = (d["predicted_relative_score"].values, d["y"].values, d["video"].values, d["pid"].values)
        r = wcell_r(pred, y, vid)
        # learner-level permutation: shuffle complete label vectors between learners
        Y = d.pivot(index="pid", columns="video", values="y")
        pids = np.array(Y.index)
        null = np.empty(N_PERM)
        for b in range(N_PERM):
            mp = dict(zip(pids, rng.permutation(pids)))
            yp = Y.reindex([mp[p_] for p_ in pid]).values[np.arange(len(d)), [list(Y.columns).index(v) for v in vid]]
            ok = ~np.isnan(yp)
            null[b] = wcell_r(pred[ok], yp[ok], vid[ok])
        p = float((1 + np.sum(null >= r)) / (N_PERM + 1))
        lu, li = np.unique(pid, return_inverse=True)
        vu, vi = np.unique(vid, return_inverse=True)
        bl, b2 = [], []
        for _ in range(N_BOOT):
            wl = np.bincount(rng.integers(0, len(lu), len(lu)), minlength=len(lu))[li].astype(float)
            wv = np.bincount(rng.integers(0, len(vu), len(vu)), minlength=len(vu))[vi]
            bl.append(wcell_r(pred, y, vid, wl))
            b2.append(wcell_r(pred, y, vid, wl * wv))
        yb = d.groupby("video")["y"].rank(pct=True).values <= 1 / 3
        auc = np.mean([roc_auc_score(yb[vid == v], -pred[vid == v]) for v in vu if 0 < yb[vid == v].sum() < (vid == v).sum()])
        res[win] = {"n_recordings": len(d), "n_learners": len(lu), "r": r, "p_one_sided": p,
                    "learner_ci": list(np.nanpercentile(bl, [2.5, 97.5])),
                    "learner_x_video_ci": list(np.nanpercentile(b2, [2.5, 97.5])), "at_risk_auc": float(auc)}
        if win in ("15s", "100%"):
            pvals["S2" if win == "15s" else "S1"] = p
    order = sorted(pvals, key=pvals.get)
    holm, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, (len(order) - i) * pvals[k])
        holm[k] = min(1.0, run)
    out["results"] = res
    out["primary"] = {k: {"p_one_sided": pvals[k], "p_holm": holm[k], "supported_at_alpha_05": holm[k] < 0.05}
                      for k in pvals}
    if DEV_ESTIMATE["r"] is not None:
        lo, hi = res["100%"]["learner_x_video_ci"]
        out["consistent_with_development"] = bool(hi >= DEV_ESTIMATE["two_way_lo"] and lo <= DEV_ESTIMATE["two_way_hi"])
    with open(os.path.join(HERE, "outputs", "sealed_exp2_evaluation.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
