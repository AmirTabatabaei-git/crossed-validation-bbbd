"""
Early prediction of learning from physiological signals during educational videos.

Worked example of "Validating predictions when learners are crossed with stimuli: A worked
example with physiological synchrony during educational videos", run on the Brain, Body, and
Behavior Dataset (BBBD). The script covers the whole analysis: outcome audit, feature
extraction, cross-validation under the four hold-out schemes, inference, the exploratory
analyses, the leakage simulation, and every figure and table.

The pre-specified primary family is listed in PRESPECIFIED below. Everything else is
exploratory (outputs/tables/analysis_register.csv lists each analysis and its status).

Usage
    python early_prediction_analysis.py    a few minutes with the caches, 1.5-2 h on 20 cores without
    FORCE=1 python early_prediction_analysis.py    recompute every cache
    QUICK=1 python early_prediction_analysis.py    quick smoke test, written to outputs_quick/

Set BBBD_DATA to the BBBD folder that contains "Experiment 1" ... "Experiment 5" if it is not
found automatically. Results are written to outputs/: figures (PDF, SVG, PNG, TIFF and the
plotted values as CSV), tables, key_results.md, results_values.json, summary.json and
run_log.txt.
"""

# %% Configuration
import os
import sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")      # parallelism is handled by joblib workers
import re
import json
import time
import glob
import pickle
import platform
import warnings

import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.linalg import eigh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
import sklearn
import statsmodels
import statsmodels.formula.api as smf
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

warnings.filterwarnings("ignore")

# numexpr rejects the column name "exp" (a builtin); evaluate queries in Python and
# resolve "@variables" explicitly in the caller's namespace.
_pd_query = pd.DataFrame.query


def _query(self, expr, **kw):
    kw.setdefault("engine", "python")
    if "local_dict" not in kw:
        fr = sys._getframe(1)
        kw["local_dict"], kw["global_dict"] = dict(fr.f_locals), fr.f_globals
    return _pd_query(self, expr, **kw)


pd.DataFrame.query = _query

HERE = os.path.dirname(os.path.abspath(__file__))
def _find_data():
    """BBBD BIDS release: the first 'Dataset' folder found walking up from this script."""
    d = HERE
    for _ in range(6):
        cand = os.path.join(d, "Dataset")
        if os.path.isdir(os.path.join(cand, "Experiment 1")):
            return cand
        d = os.path.dirname(d)
    return os.path.abspath(os.path.join(HERE, "..", "..", "..", "Dataset"))


DATA = os.environ.get("BBBD_DATA") or _find_data()
# BBBD version 1.2.0 (06 Nov 2026) changed only metadata and questionnaire files: the CRC-32 of every
# file in the five experiment archives was compared with version 1.1 and all recordings and
# derivatives are byte-identical. The 64 changed files are kept in data_bbbd_v1.2/ and read in place
# of their version 1.1 counterparts (v11=True reads the version 1.1 file, e.g. for the sealed model).
DATA_V12 = os.path.join(HERE, "data_bbbd_v1.2")


def dpath(e, *parts, v11=False):
    p = os.path.join(DATA_V12, f"Experiment {e}", *parts)
    return p if not v11 and os.path.exists(p) else os.path.join(DATA, f"Experiment {e}", *parts)
OUT = os.path.join(HERE, "outputs")
FIG = os.path.join(OUT, "figures")
TAB = os.path.join(OUT, "tables")
CACHE = os.path.join(OUT, "cache")
for d in (OUT, FIG, TAB, CACHE):
    os.makedirs(d, exist_ok=True)
FORCE = os.environ.get("FORCE", "0") == "1"
QUICK = os.environ.get("QUICK", "0") == "1"
if QUICK:                                   # smoke test writes elsewhere
    OUT = os.path.join(HERE, "outputs_quick")
    FIG, TAB = os.path.join(OUT, "figures"), os.path.join(OUT, "tables")
    for d in (OUT, FIG, TAB):
        os.makedirs(d, exist_ok=True)
CACHE_M = os.path.join(OUT, "cache_models")   # model-level caches (separate in QUICK mode)
CACHE_SAL = os.path.join(HERE, "outputs", "cache_saliency")   # DeepGaze IIE traces (saliency_reference.py)
os.makedirs(CACHE_M, exist_ok=True)

SEED = 20261023
FS = 128                     # all BBBD derivatives are at 128 Hz
BIN_S = 5                     # bin length (s)
SPB = FS * BIN_S
EYE_DS = 4                    # gaze/pupil downsampling for ISC (-> 32 Hz)
HR_DS = 32                    # heart-rate downsampling for ISC (-> 4 Hz)
WINDOWS = ["15s", "25%", "50%", "75%", "100%"]
W15, W100 = 0, 4
N_REP_T1 = 2 if QUICK else 10  # repeats of 5-fold learner-grouped CV
N_REP_T3 = 1 if QUICK else 5   # repeats of (video x 5-fold learner) CV
N_PERM = 20 if QUICK else 1000
N_BOOT = 100 if QUICK else 2000
N_BOOT2 = 50 if QUICK else 1000  # two-way (learner x video) bootstrap
MIN_REF = 5
HOLDOUT_FRAC = 0.0             # all labelled learners pooled in cross-validation (no separate subset)
ORIGINAL_SPLIT = os.path.join(HERE, "outputs", "tables", "original_split")   # 70/30 split results (static)
NI_MARGIN = 0.10              # non-inferiority margin on r (pre-specified)
DECISION_COST_RATIO = 3       # decision example: cost of a missed at-risk learner / unnecessary review
REF_SIZES = (2, 3, 5, 8, 10, 15, 20)   # reference-viewer dose-response
REFFREE_ALT = ["Reference-free eye, self-referenced", "Reference-free eye + saliency synchrony",
               "Reference-free physiology, self-referenced", "Reference-free physiology + saliency synchrony",
               "Reference-free eye + saliency synchrony [excl. Enzyme]",
               "Reference-free physiology + saliency synchrony [excl. Enzyme]",
               "Reference-free eye (no other viewers) [excl. Enzyme]",
               "Reference-free physiology (no other viewers) [excl. Enzyme]"]
LOVO_VIDEOS = []              # evaluated videos that also occur in Exp 2 (set in main)
CLIP_Z = 4.0
N_JOBS = max(1, min(18, (os.cpu_count() or 2) - 2))
ALPHAS = np.logspace(-2, 5, 29)

PRESPECIFIED = """
Specified in an internal analysis plan before the validation subset was evaluated
(not publicly registered).  Estimand: within-cell r (no outcome normalisation).
  Primary model: ridge, stimulus-referenced robust normalisation.
  Primary family (development CV, Holm-adjusted, learner-level permutation):
    P1 Eye (Exp 1+3+4), T3 new learners+videos, first 15 s: r > 0
    P2 Eye, T3, 100 %: r > 0
    P3 Eye+EEG+HR (Exp 3+4), T3, 15 s: r > 0
    P4 Eye+EEG+HR, T3, 100 %: r > 0
  Non-inferiority (fixed sequence 75 -> 50 -> 25 % -> 15 s vs 100 %, Eye, T3):
    one-sided 95 % lower bound of r(window) - r(100 %) > -0.10
  Validation subset (30 % of learners; evaluated during model development, hence not
  independent confirmation) and Exp 5 (condition shift).
"""

# Colour roles (fixed categorical order; text stays in neutral ink)
C1_, C2_, C3_, C4_, C5_ = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#eda100"
C_GREY, INK, INK2 = "#9a9893", "#0b0b0b", "#52514e"
# fixed colour meanings across all figures: orange marks held-out test data only
COL_EYE, COL_EYE_LIGHT = C1_, "#9fc2ee"      # eye model (Exp 1+3+4); light: 15 s or secondary
COL_MM, COL_MM_LIGHT = C3_, "#8fd8bd"        # all-modality (eye + EEG + heart rate) model
COL_EEG, COL_HR, COL_TEST = C4_, C5_, C2_
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 10,
    "axes.labelsize": 9, "axes.edgecolor": "#b5b3ad", "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#e7e6e2",
    "grid.linewidth": 0.6, "lines.linewidth": 2, "legend.frameon": False,
    "axes.axisbelow": True, "text.color": INK, "font.family": "DejaVu Sans"})

LOG_PATH = os.path.join(OUT, "run_log.txt")


def log(*a):
    msg = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(LOG_PATH, "a", encoding="utf8") as fh:
        fh.write(msg + "\n")


def md_table(df, digits=3):
    """Markdown table without optional dependencies."""
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "NA" if np.isnan(v) else f"{v:.{digits}f}"
        return str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep] + body)


VIDEO = {
    1: {1: "Stars", 2: "LightBulbs", 3: "Immune", 4: "Internet", 5: "BoysGirls"},
    2: {1: "Stars", 2: "LightBulbs", 3: "Immune", 4: "Internet", 5: "BoysGirls"},
    3: {1: "Mosquitoes", 2: "Related", 3: "WorkEnergy", 4: "Dielectrics",
        5: "Planets", 6: "Enzyme"},
    4: {1: "Stars", 2: "Immune", 3: "Related", 4: "LightBulbs", 5: "Mosquitoes",
        6: "Enzyme"},
    5: {1: "Stars", 2: "Immune", 3: "Related"},
}
QUIZ_SESSION = {1: 1, 2: 1, 3: 1, 4: 2, 5: 2}     # session preceding the quiz
VIDEO_TITLE = {"Stars": "Why are stars star-shaped?", "LightBulbs": "How modern light bulbs work",
               "Immune": "The immune system explained: Bacteria", "Internet": "Who invented the internet, and why?",
               "BoysGirls": "Why do we have more boys than girls?",
               "Mosquitoes": "What would happen if mosquitoes went extinct?", "Related": "Are we all related?",
               "WorkEnergy": "Work and the work-energy principle", "Dielectrics": "Dielectrics in capacitor circuits",
               "Planets": "How do people measure planets and suns?",
               "Enzyme": "Three factors that may alter the action of an enzyme"}
CONDITION = {1: "intentional", 2: "incidental", 3: "intentional",
             4: "incidental", 5: "intervention"}
LABELLED_EXPS = [1, 3, 4, 5]
DEV_EXPS = [1, 3, 4]

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30),
         "total": (1, 30)}
NOISE_BAND = (15, 17)         # 16-Hz electrical artefact documented for Exp 4/5
REGIONS = ["F", "C", "P", "O"]


def region_of(lab):
    if re.match(r"^(Fp|AF|F)(\d|z)", lab) and not lab.startswith(("FC", "FT")):
        return "F"
    if re.match(r"^(FC|C)(\d|z)", lab) and not lab.startswith("CP"):
        return "C"
    if re.match(r"^(CP|P)(\d|z)", lab) and not lab.startswith("PO"):
        return "P"
    if re.match(r"^(PO|O|Iz)", lab):
        return "O"
    return None


# Bin-level raw measures per recording
EYE_BIN = ["blink_n", "blink_dur", "fix_n", "fix_dur", "sacc_n", "sacc_amp",
           "gaze_sd", "track_loss", "pupil_mean", "pupil_sd"]
EEG_BIN = [f"pow_{b}_{r}" for r in REGIONS for b in BANDS]
HR_BIN = ["hr_sum", "hr_sq", "hr_n", "rr_sq", "rr_n"]
RAW_BIN = EYE_BIN + EEG_BIN + HR_BIN
RI = {k: i for i, k in enumerate(RAW_BIN)}
PAIR_SIGNALS = ["gx", "gy", "pu", "gd", "e1", "e2", "e3", "hr",    # "hr" is window-level
                "gk1", "gk3", "gl"]                                # gaze density (1, 3 deg), lagged ISC
SIG_IDX = {k: i for i, k in enumerate(PAIR_SIGNALS)}
N_BIN_PAIRS = 10                  # per-bin pair channels stored in video_pairs (all but "hr")


def pair_channel(s):
    """Index of signal s in the per-bin pair array (which has no 'hr' channel)."""
    return SIG_IDX[s] if SIG_IDX[s] < SIG_IDX["hr"] else SIG_IDX[s] - 1


GAZE_SIGMAS = (1.0, 3.0)          # Gaussian kernel widths (deg visual angle), fixed a priori
LAGS_S = (-1.0, -0.5, 0.0, 0.5, 1.0)  # lag tolerance for lagged gaze ISC (s)
RIEM_BANDS = {"theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}
RIEM_SHRINK = 0.05                # covariance shrinkage towards scaled identity (fixed a priori)
N_TRI = 64 * 65 // 2

# Window-level features
EYE_OCULO = ["blink_rate", "blink_dur", "fix_rate", "fix_dur", "sacc_rate",
             "sacc_amp", "gaze_sd", "track_loss"]
EYE_PUPIL_RAW = ["pupil_mean", "pupil_sd", "pupil_slow_sd"]
EYE_PUPIL = EYE_PUPIL_RAW + ["isc_pupil"]
EYE_SYNC = ["isc_gaze", "gaze_dist"]
EEG_SPEC = [f"rel_{b}_{r}" for r in REGIONS for b in ["delta", "theta", "alpha", "beta"]]
EEG_SYNC = ["isc_eeg1", "isc_eeg2", "isc_eeg3"]
HR_RAW = ["hr_mean", "hr_sd", "rmssd"]
HR_ALL = HR_RAW + ["isc_hr"]
EYE_ALL = EYE_OCULO + EYE_PUPIL + EYE_SYNC
EEG_ALL = EEG_SPEC + EEG_SYNC
ALL_SYNC = EYE_SYNC + ["isc_pupil"] + EEG_SYNC + ["isc_hr"]
RAW_WIN = EYE_OCULO + EYE_PUPIL_RAW + EEG_SPEC + HR_RAW
RAW_IDX = {k: i for i, k in enumerate(RAW_WIN)}
ISC_DEF = {"isc_gaze": ["gx", "gy"], "isc_pupil": ["pu"], "gaze_dist": ["gd"],
           "isc_eeg1": ["e1"], "isc_eeg2": ["e2"], "isc_eeg3": ["e3"], "isc_hr": ["hr"],
           "gaze_dens_1": ["gk1"], "gaze_dens_3": ["gk3"], "isc_gaze_lag": ["gl"]}
LOG_FEATS = {"gaze_dens_1", "gaze_dens_3"}      # log of the mean kernel density under references
EYE_REFFREE = EYE_OCULO + EYE_PUPIL_RAW
# extended signal-processing features (exploratory)
EYE_DENS = ["gaze_dens_1", "gaze_dens_3"]
EYE_DYN = ["dyn_gaze_low", "dyn_gaze_slope", "dyn_gaze_sd"]
EYE_NEW = EYE_DENS + ["isc_gaze_lag"] + EYE_DYN
EEG_DYN = ["dyn_eeg_low", "dyn_eeg_slope", "dyn_eeg_sd"]
EEG_TYP = [f"eeg_typ_{b}" for b in RIEM_BANDS]
DYN_DEF = {"dyn_gaze": "gaze", "dyn_eeg": "eeg"}
RIEM_TS = "RIEM_TS"               # token: 3 x 2080 log-Euclidean tangent-space coordinates
TRAITS_MM = ["age", "sex_f", "gpa", "digit_span", "asrs_inatt", "asrs_hyper"]
TRAITS_EYE = ["age", "sex_f", "gpa"]


def deriv_path(e, ses, sub, st, mod, desc, ext="tsv.gz"):
    return os.path.join(DATA, f"Experiment {e}", "derivatives", sub, f"ses-{ses:02d}",
                        mod, f"{sub}_ses-{ses:02d}_task-stim{st:02d}_desc-{desc}.{ext}")


# %% Outcome audit: label validity, reliability, Exp 2 verification
def load_scores(e, v11=False):
    df = pd.read_csv(dpath(e, "phenotype", "stimuli_questionnaire_scores.tsv", v11=v11), sep="\t",
                     na_values=["n/a"])
    stim = [c for c in df.columns if c.startswith("stim")][0]
    if e in (1, 2):
        num, den = "memory_score", "total_memory_questions"
    elif e == 3:
        num, den = "score", "total_questions"
    else:
        num, den = "total_score", "total_questions"
    out = pd.DataFrame({"exp": e, "sub": df["participant_id"],
                        "stim": df[stim].astype(int), "y": df[num] / df[den]})
    if e in (1, 2):
        out["domain"] = df["domain_score"] / df["total_domain_questions"]
    return out


def load_items(e, v11=False):
    q = pd.read_csv(dpath(e, "phenotype", "stimuli_questionnaire.tsv", v11=v11), sep="\t", na_values=["n/a"])
    q = q.rename(columns={"stim_no": "stim", "stimulus_id": "stim",
                          "question_number": "item", "question_no": "item",
                          "correctanswer": "correct_answer"})
    if e in (1, 2):
        q["val"] = q["is_correct"].astype(float)
    else:
        q["val"] = q["score"].astype(float)
        q["question_type"] = "memory"
    # Exp 1 numbers items within each video, Exp 2 globally: align by position in video
    q["item_in_stim"] = q.groupby(["question_type", "stim"])["item"].rank(method="dense").astype(int)
    return q


def cronbach_alpha(M):
    M = M[~np.isnan(M).any(1)]
    k = M.shape[1]
    if k < 2 or len(M) < 5:
        return np.nan
    tv = M.sum(1).var(ddof=1)
    return k / (k - 1) * (1 - M.var(0, ddof=1).sum() / tv) if tv > 0 else np.nan


def run_outcome_audit():
    log("Section 1: outcome audit")
    rng = np.random.default_rng(SEED)

    def reliability(e, v11=False):
        sc = load_scores(e, v11)
        W = sc.pivot(index="sub", columns="stim", values="y").dropna()
        Z = (W - W.mean()) / W.std()
        rs = []
        for _ in range(1000):
            p = rng.permutation(np.array(W.columns))
            h = len(p) // 2
            rs.append(np.corrcoef(Z[p[:h]].mean(1), Z[p[h:]].mean(1))[0, 1])
        r = float(np.mean(rs))
        k = W.shape[1]
        ms_s = k * Z.mean(1).var(ddof=1)
        ms_e = ((Z.sub(Z.mean(1), axis=0)) ** 2).values.sum() / ((len(Z) - 1) * (k - 1))
        it = load_items(e, v11)
        it = it[it["question_type"] == "memory"]
        alphas = []
        for st, g in it.groupby("stim"):
            M = g.pivot_table(index="participant_id", columns="item", values="val").values
            alphas.append({"exp": e, "stim": st, "video": VIDEO[e][st],
                           "alpha_KR20": cronbach_alpha(M), "n": len(M)})
        return ({"exp": e, "condition": CONDITION[e], "n_participants": len(W),
                 "n_videos": k, "mean_prop_correct": sc["y"].mean(),
                 "split_half_r": r, "spearman_brown": 2 * r / (1 + r),
                 "ICC_single_video": (ms_s - ms_e) / (ms_s + (k - 1) * ms_e),
                 "mean_KR20": np.nanmean([a_["alpha_KR20"] for a_ in alphas])}, alphas)
    out = [reliability(e) for e in range(1, 6)]
    rel = pd.DataFrame([o[0] for o in out])
    al = pd.DataFrame([a_ for o in out for a_ in o[1]])
    rel.to_csv(os.path.join(TAB, "audit_outcome_reliability.csv"), index=False)
    al.to_csv(os.path.join(TAB, "audit_quiz_internal_consistency.csv"), index=False)
    # display table: the Exp 2 labels as released in version 1.1 next to the corrected version 1.2
    rel11 = reliability(2, v11=True)[0]
    disp = pd.concat([rel.assign(release="1.2"), pd.DataFrame([rel11]).assign(release="1.1")], ignore_index=True)
    disp["experiment"] = [f"{e} (v{r_})" if e == 2 else str(e) for e, r_ in zip(disp["exp"], disp["release"])]
    disp = disp.sort_values(["exp", "release"]).reset_index(drop=True)
    disp.to_csv(os.path.join(TAB, "audit_outcome_reliability_display.csv"), index=False)

    # Exp 2 verification against Exp 1 (same videos, same questions); Exp 2 as released in
    # version 1.1 (labels indistinguishable from random responding) and as corrected in version 1.2
    q1, q2, q2o = load_items(1), load_items(2), load_items(2, v11=True)
    j1 = json.load(open(dpath(1, "phenotype", "stimuli_questionnaire.json"), encoding="utf8"))
    j2 = json.load(open(dpath(2, "phenotype", "stimuli_questionnaire.json"), encoding="utf8"))
    num = lambda k: int(re.sub(r"\D", "", k))

    def flat(j, kind, t):
        """Ordered list of question texts / option tuples (Exp 1 nests by video)."""
        d = j[kind][t]
        items = ([v for st in sorted(d, key=num) for _, v in sorted(d[st].items(), key=lambda kv: num(kv[0]))]
                 if next(iter(d)).startswith("stim") else [v for _, v in sorted(d.items(), key=lambda kv: num(kv[0]))])
        norm = lambda x: x.strip().lower()
        return [norm(v) if isinstance(v, str) else tuple(norm(o) for _, o in sorted(v.items(), key=lambda kv: num(kv[0])))
                for v in items]
    same_q = {t: flat(j1, "questions", t) == flat(j2, "questions", t) for t in ("domain", "memory")}
    same_a = {t: flat(j1, "answers", t) == flat(j2, "answers", t) for t in ("domain", "memory")}
    ver, item_acc = [], {}
    for t in ("domain", "memory"):
        key = ["stim", "item_in_stim"]
        a1 = q1[q1["question_type"] == t].groupby(key)["val"].mean()
        for e, q, rl in ((1, q1, "1.2"), (2, q2o, "1.1"), (2, q2, "1.2")):
            s = q[q["question_type"] == t]
            a2 = s.groupby(key)["val"].mean()
            n2 = s.groupby(key)["val"].count()
            common = a1.index.intersection(a2.index)
            r_items, p_items = stats.pearsonr(a1[common], a2[common]) if e == 2 else (np.nan, np.nan)
            if e == 2:
                item_acc[(t, rl)] = (a1, a2)
            k2 = (a2 * n2).round()
            chi_disp = (((k2 - 0.25 * n2) ** 2) / (n2 * 0.25 * 0.75)).sum()
            p_disp = stats.chi2.sf(chi_disp, len(n2) - 1)
            cnt = s["answer"].value_counts().reindex([1, 2, 3, 4]).fillna(0).values
            chi, p_unif = stats.chisquare(cnt)
            pacc = s.groupby("participant_id")["val"].agg(["mean", "count"])
            exp_var = (0.25 * 0.75 / pacc["count"]).mean()
            ver.append({"exp": e, "release": rl, "experiment": f"{e} (v1.1)" if rl == "1.1" else str(e),
                        "question_type": t, "n_answers": int(cnt.sum()),
                        "prop_options": "/".join(f"{c / cnt.sum():.3f}" for c in cnt),
                        "chi2_uniform_options": chi, "p_uniform": p_unif,
                        "mean_accuracy": s["val"].mean(),
                        "participant_acc_var_ratio_vs_binomial_chance":
                            pacc["mean"].var(ddof=1) / exp_var,
                        "item_acc_r_with_exp1_same_items": r_items,
                        "item_acc_r_p": p_items,
                        "n_common_items": len(common),
                        "exp2_item_dispersion_chi2_vs_chance": chi_disp if e == 2 else np.nan,
                        "exp2_item_dispersion_p": p_disp if e == 2 else np.nan,
                        "identical_question_text_exp1_exp2": same_q[t],
                        "identical_answer_text_exp1_exp2": same_a[t]})
    ver = pd.DataFrame(ver)
    ver.to_csv(os.path.join(TAB, "audit_exp2_label_verification.csv"), index=False)
    log(rel.round(3).to_string())
    log(ver.round(4).to_string())

    fig, ax = plt.subplots(2, 2, figsize=(FIG_W, 4.6))
    ax = ax.ravel()
    x = np.arange(1, 5)
    for j, (q, lab, c) in enumerate([(q1, "Exp 1", C1_), (q2o, "Exp 2, v1.1", C_GREY), (q2, "Exp 2, v1.2", C4_)]):
        s = q[q["question_type"] == "memory"]["answer"].value_counts(normalize=True).reindex(x)
        ax[0].bar(x + (j - 1) * 0.26, s.values, 0.24, color=c, label=lab)
    ax[0].axhline(0.25, color=INK2, lw=1, ls=":")
    ax[0].set_xticks(x)
    ax[0].set_xlabel("Option chosen (key = option 1)")
    ax[0].set_ylabel("Proportion of answers")
    ax[0].set_title("a  Response options (memory items)")
    ax[0].legend(fontsize=7)
    for rl, col in (("1.1", C_GREY), ("1.2", C4_)):
        a1, a2 = item_acc[("memory", rl)]
        common = a1.index.intersection(a2.index)
        vm = ver[(ver["exp"] == 2) & (ver["release"] == rl) & (ver["question_type"] == "memory")].iloc[0]
        ax[1].scatter(a1[common], a2[common], s=10, color=col,
                      label=f"v{rl} (r = {num_apa(vm['item_acc_r_with_exp1_same_items'])})")
    ax[1].axhline(0.25, color=INK2, lw=1, ls=":")
    ax[1].set_xlabel("Item accuracy, Exp 1")
    ax[1].set_ylabel("Same item, Exp 2")
    ax[1].set_title("b  Same items")
    ax[1].legend(fontsize=7, loc="upper left")
    d_ = disp.reset_index(drop=True)
    xs = np.arange(len(d_))
    cols = [C_GREY if r_ == "1.1" else C4_ if e == 2 else C1_ for e, r_ in zip(d_["exp"], d_["release"])]
    for a, col, lab, ttl in [(ax[2], "split_half_r", "Split-half r across videos", "c  Score consistency"),
                             (ax[3], "mean_KR20", "Mean KR-20", "d  Internal consistency")]:
        a.bar(xs, d_[col], color=cols, width=0.6)
        a.axhline(0, color=INK2, lw=0.8)
        for xx_, v in zip(xs, d_[col]):
            a.text(xx_, v + (0.03 if v >= 0 else -0.09), num_apa(v), ha="center", fontsize=8)
        a.set_xlabel("Experiment")
        a.set_xticks(xs)
        a.set_xticklabels([t_.replace(" (v1.1)", "\nv1.1") for t_ in d_["experiment"]])
        a.set_ylabel(lab)
        a.set_ylim(min(-0.25, d_[col].min() - 0.15), d_[col].max() + 0.25)   # room for the value labels
        a.set_title(ttl)
    fig.tight_layout()
    save_figure(fig, "figS2_exp2_label_audit", ver)
    return rel, al, ver


# %% Readers
def read_bdf(path):
    """Minimal BDF (24-bit EDF) reader returning (labels, data[ch, samples] in uV)."""
    with open(path, "rb") as fh:
        raw = fh.read()
    h = raw[:256].decode("latin1")
    nb, nrec, ns = int(h[184:192]), int(h[236:244]), int(h[252:256])
    H = raw[256:nb].decode("latin1")
    labels = [H[i * 16:(i + 1) * 16].strip() for i in range(ns)]
    o = 16 * ns + 80 * ns + 8 * ns

    def num(off):
        return np.array([float(H[off + i * 8: off + (i + 1) * 8]) for i in range(ns)])
    pmin, pmax, dmin, dmax = num(o), num(o + 8 * ns), num(o + 16 * ns), num(o + 24 * ns)
    o += 32 * ns + 80 * ns
    spr = np.array([int(H[o + i * 8: o + (i + 1) * 8]) for i in range(ns)])
    a = np.frombuffer(raw[nb:nb + nrec * ns * spr[0] * 3], dtype=np.uint8)
    a = a.reshape(nrec, ns, spr[0], 3).astype(np.int32)
    v = a[..., 0] | (a[..., 1] << 8) | (a[..., 2] << 16)
    v = np.where(v >= (1 << 23), v - (1 << 24), v)
    v = v.transpose(1, 0, 2).reshape(ns, -1).astype(np.float64)
    gain = (pmax - pmin) / (dmax - dmin)
    return labels, (v - dmin[:, None]) * gain[:, None] + pmin[:, None]


def bdf_length(path):
    with open(path, "rb") as fh:
        h = fh.read(256).decode("latin1")
    return int(h[236:244]) * int(round(float(h[244:252]))) * FS


def read_cont(path):
    return pd.read_csv(path, sep="\t", header=None).values.astype(float)


def read_events(path):
    try:
        return pd.read_csv(path, sep="\t")
    except (pd.errors.EmptyDataError, FileNotFoundError):
        return pd.DataFrame()


_REF_LABELS = []


def eeg_labels():
    if not _REF_LABELS:
        f = sorted(glob.glob(os.path.join(DATA, "Experiment 3", "derivatives", "sub-*",
                                          "ses-01", "eeg", "*.bdf")))[0]
        _REF_LABELS.extend(read_bdf(f)[0])
    return _REF_LABELS


SOS_BS = signal.butter(4, NOISE_BAND, btype="bandstop", fs=FS, output="sos")


def load_eeg(path, L=None):
    labs, X = read_bdf(path)
    X = X[[labs.index(l) for l in eeg_labels()]]
    if L is not None:
        X = X[:, :L]
    X = X - X.mean(1, keepdims=True)
    return signal.sosfiltfilt(SOS_BS, X, axis=1)


# %% EEG synchrony: CorrCA spatial filters from an external cohort (Exp 2)
def corrca_video_stats(e, ses, st):
    files = sorted(glob.glob(deriv_path(e, ses, "sub-*", st, "eeg", "eeg", "bdf")))
    L = min(bdf_length(f) for f in files)
    S, Rw, n = None, np.zeros((64, 64)), 0
    for f in files:
        X = load_eeg(f, L)
        S = X.copy() if S is None else S + X
        Rw += X @ X.T
        n += 1
    return Rw / L, (S @ S.T - Rw) / (n - 1) / L, n


def corrca_solve(Rw, Rb, gamma, k=3):
    ev = np.linalg.eigvalsh(Rw)
    lam, V = eigh(Rb, (1 - gamma) * Rw + gamma * ev.mean() * np.eye(len(Rw)))
    return V[:, np.argsort(lam)[::-1][:k]]


def run_corrca():
    p = os.path.join(CACHE, "corrca.npz")
    if os.path.exists(p) and not FORCE:
        d = np.load(p)
        return d["W"], d["A"], float(d["gamma"])
    log("Section 3: CorrCA on Exp 2 EEG (attentive session; labels unused)")
    sv = Parallel(n_jobs=5)(delayed(corrca_video_stats)(2, 1, st) for st in range(1, 6))
    # the grid extends below 0.005 so that the optimum does not lie on its boundary
    gammas = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
    score = []
    for g in gammas:          # leave-one-video-out held-out ISC (within Exp 2 only)
        s = 0
        for v in range(5):
            W = corrca_solve(sum(x[0] for i, x in enumerate(sv) if i != v),
                             sum(x[1] for i, x in enumerate(sv) if i != v), g)
            s += (np.diag(W.T @ sv[v][1] @ W) / np.diag(W.T @ sv[v][0] @ W)).sum()
        score.append(s / 5)
    g = gammas[int(np.argmax(score))]
    Rw, Rb = sum(x[0] for x in sv), sum(x[1] for x in sv)
    W = corrca_solve(Rw, Rb, g)
    A = Rw @ W @ np.linalg.inv(W.T @ Rw @ W)
    sgn = np.sign(A[eeg_labels().index("Fz")])
    W, A = W * sgn, A * sgn
    log(f"  gamma={g}; held-out ISC by gamma: {dict(zip(gammas, np.round(score, 4)))}")
    np.savez(p, W=W, A=A, gamma=g)
    return W, A, g


def corrca_lovo_vdata(vdata, W, gamma):
    """Sensitivity analysis for filter leakage: the CorrCA filters were fitted on Exp 2 EEG,
    whose videos partly reappear in the evaluated cohorts.  For every evaluated video that
    is also an Exp 2 video, the filters are refitted on Exp 2 without that video (same
    gamma; components matched to the full-data filters by their forward models), the
    recordings of that video are re-projected, and its EEG-component ISC matrices are
    recomputed.  Returns a copy of vdata with these videos replaced."""
    p = os.path.join(CACHE, "corrca_lovo_pairs.pkl")
    if os.path.exists(p) and not FORCE:
        with open(p, "rb") as fh:
            new = pickle.load(fh)
    else:
        log("CorrCA leave-one-video-out filters (filter-leakage sensitivity)")
        sv = Parallel(n_jobs=5)(delayed(corrca_video_stats)(2, 1, st) for st in range(1, 6))
        Rw_all = sum(x[0] for x in sv)
        A_all = Rw_all @ W @ np.linalg.inv(W.T @ Rw_all @ W)
        meta = {c["video"]: [] for c in vdata["cells"]}
        for c in vdata["cells"]:
            meta[c["video"]].append(c)
        new = {}
        for i2, st2 in enumerate(range(1, 6)):
            v = VIDEO[2][st2]
            if v not in vdata["videos"] or not any(c["has_eeg"].any() for c in meta.get(v, [])):
                continue
            Rw = sum(x[0] for j, x in enumerate(sv) if j != i2)
            Wv = corrca_solve(Rw, sum(x[1] for j, x in enumerate(sv) if j != i2), gamma)
            Av = Rw @ Wv @ np.linalg.inv(Wv.T @ Rw @ Wv)
            C = np.corrcoef(A_all.T, Av.T)[:3, 3:]
            order = [int(np.argmax(np.abs(C[k]))) for k in range(3)]
            Wv = Wv[:, order] * np.sign(C[np.arange(3), order])
            d = vdata["videos"][v]
            nb = d["nb"]
            Y = np.full((3, len(d["recs"]), nb * SPB), np.nan, np.float32)
            jobs = []
            for c in meta[v]:
                for s_, ok in zip(c["subs"], c["has_eeg"]):
                    if ok:
                        jobs.append((d["recs"].index((c["exp"], s_)),
                                     deriv_path(c["exp"], QUIZ_SESSION[c["exp"]], s_, c["stim"], "eeg", "eeg", "bdf"),
                                     c["nb"] * SPB))
            proj = Parallel(n_jobs=min(N_JOBS, 8))(delayed(lambda pth, L: (Wv.T @ load_eeg(pth, L)).astype(np.float32))(pth, L)
                                                   for _, pth, L in jobs)
            for (ri, _, _), Yr in zip(jobs, proj):
                Y[:, ri] = Yr[:, :nb * SPB]
            new[v] = np.stack([pairwise_corr_bins(Y[k], SPB) for k in range(3)])
            log(f"  {v}: {len(jobs)} recordings re-projected; |r| of matched forward models "
                f"{np.round(np.abs(C[np.arange(3), order]), 3)}")
        with open(p, "wb") as fh:
            pickle.dump(new, fh, protocol=4)
    out = {"cells": vdata["cells"], "videos": dict(vdata["videos"])}
    for v, E in new.items():
        d = dict(vdata["videos"][v])
        P = d["pairs"].copy()
        P[SIG_IDX["e1"]:SIG_IDX["e3"] + 1] = E
        d["pairs"] = P
        out["videos"][v] = d
    return out, sorted(new)


# %% Feature extraction: per recording bins + per-video pairwise matrices
_F_WELCH = np.fft.rfftfreq(256, 1 / FS)
_BAND_MASK = {}
for _b, (_lo, _hi) in BANDS.items():
    _m = (_F_WELCH >= _lo) & (_F_WELCH < _hi)
    _BAND_MASK[_b] = _m & ~((_F_WELCH >= NOISE_BAND[0]) & (_F_WELCH <= NOISE_BAND[1]))


def eye_record(e, ses, sub, st, L):
    gz = read_cont(deriv_path(e, ses, sub, st, "eyetrack", "gaze_visualangle_eyetrack"))[:L, 2:4]
    pu = read_cont(deriv_path(e, ses, sub, st, "eyetrack", "pupil_eyetrack"))[:L, 0]
    bl = read_events(deriv_path(e, ses, sub, st, "eyetrack", "blinks"))
    fx = read_events(deriv_path(e, ses, sub, st, "eyetrack", "fixations"))
    sc = read_events(deriv_path(e, ses, sub, st, "eyetrack", "saccades"))
    it = read_events(deriv_path(e, ses, sub, st, "eyetrack", "gaze_interpolation_timestamps"))
    nb = L // SPB
    edges = np.arange(nb + 1) * BIN_S

    def hist(df, w=None):
        if len(df) == 0:
            return np.zeros(nb)
        return np.histogram(df["start_time"].values, edges, weights=w)[0].astype(float)
    out = np.zeros((nb, len(EYE_BIN)))
    out[:, 0] = hist(bl)
    out[:, 1] = hist(bl, bl["duration"].values if len(bl) else None)
    out[:, 2] = hist(fx)
    out[:, 3] = hist(fx, fx["duration"].values if len(fx) else None)
    out[:, 4] = hist(sc)
    if len(sc):
        out[:, 5] = hist(sc, np.hypot(sc["end_vdx"] - sc["start_vdx"],
                                      sc["end_vdy"] - sc["start_vdy"]).values)
    out[:, 6] = np.sqrt(gz[:nb * SPB].reshape(nb, SPB, 2).var(1).sum(1))
    lost = np.zeros(nb * SPB, bool)
    for s0, s1 in (it[["start_time", "end_time"]].values if len(it) else []):
        lost[int(s0 * FS):int(np.ceil(s1 * FS))] = True
    out[:, 7] = lost[:nb * SPB].reshape(nb, SPB).mean(1)
    pb = pu[:nb * SPB].reshape(nb, SPB)
    out[:, 8], out[:, 9] = pb.mean(1), pb.std(1)
    g32 = gz[:nb * SPB].reshape(-1, EYE_DS, 2).mean(1)
    p32 = pu[:nb * SPB].reshape(-1, EYE_DS).mean(1)
    return out, g32.astype(np.float32), p32.astype(np.float32)


def eeg_record(path, W, L):
    X = load_eeg(path, L)
    nb = L // SPB
    _, P = signal.welch(X[:, :nb * SPB].reshape(64, nb, SPB), fs=FS, nperseg=256,
                        noverlap=128, axis=-1)
    reg = np.array([region_of(l) for l in eeg_labels()])
    out = np.zeros((nb, len(EEG_BIN)))
    j = 0
    for r in REGIONS:
        Pr = P[reg == r].mean(0)
        for b in BANDS:
            out[:, j] = Pr[:, _BAND_MASK[b]].sum(-1)
            j += 1
    return out, (W.T @ X[:, :nb * SPB]).astype(np.float32)


def hr_record(e, ses, sub, st, L):
    """Heart rate per bin (sum, sum of squares, n) and RMSSD terms; 4-Hz HR series."""
    hr = read_cont(deriv_path(e, ses, sub, st, "beh", "heartrate"))[:L, 0]
    hr = np.where((hr > 35) & (hr < 200), hr, np.nan)
    nb = L // SPB
    out = np.zeros((nb, len(HR_BIN)))
    hb = np.pad(hr, (0, max(0, nb * SPB - len(hr))), constant_values=np.nan)[:nb * SPB]
    hb = hb.reshape(nb, SPB)
    out[:, 0] = np.nansum(hb, 1)
    out[:, 1] = np.nansum(hb ** 2, 1)
    out[:, 2] = (~np.isnan(hb)).sum(1)
    rp = read_events(deriv_path(e, ses, sub, st, "beh", "rpeak_timestamps"))
    if len(rp) > 3:
        t = np.sort(pd.to_numeric(rp.iloc[:, 0], errors="coerce").dropna().values)
        rr = np.diff(t) * 1000
        drr = np.diff(rr)
        ok = ((rr[1:] > 300) & (rr[1:] < 2000) & (rr[:-1] > 300) & (rr[:-1] < 2000)
              & (np.abs(drr) < 300))
        tb = t[2:][ok]
        edges = np.arange(nb + 1) * BIN_S
        out[:, 3] = np.histogram(tb, edges, weights=drr[ok] ** 2)[0]
        out[:, 4] = np.histogram(tb, edges)[0]
    x = hb.ravel()
    valid = ~np.isnan(x)
    if valid.mean() < 0.5:
        return out, np.full(nb * SPB // HR_DS, np.nan, np.float32)
    idx = np.arange(len(x))
    x = np.interp(idx, idx[valid], x[valid])
    return out, x.reshape(-1, HR_DS).mean(1).astype(np.float32)


def extract_cell(e, ses, st, subs, W):
    p_eye = {s: deriv_path(e, ses, s, st, "eyetrack", "pupil_eyetrack") for s in subs}
    p_eeg = {s: deriv_path(e, ses, s, st, "eeg", "eeg", "bdf") for s in subs}
    p_hr = {s: deriv_path(e, ses, s, st, "beh", "heartrate") for s in subs}
    eye_ok = [s for s in subs if os.path.exists(p_eye[s])]
    eeg_ok = [s for s in subs if os.path.exists(p_eeg[s])]
    hr_ok = [s for s in subs if os.path.exists(p_hr[s])]
    subs = sorted(set(eye_ok) | set(eeg_ok))
    lens = {}
    for s in eye_ok:
        lens[s] = len(read_cont(p_eye[s]))
    for s in eeg_ok:
        lens[s] = min(lens.get(s, 10 ** 9), bdf_length(p_eeg[s]))
    L = min(lens.values()) // SPB * SPB
    nb, n = L // SPB, len(subs)
    raw = np.full((n, nb, len(RAW_BIN)), np.nan)
    G = np.full((n, L // EYE_DS, 2), np.nan, np.float32)
    Pu = np.full((n, L // EYE_DS), np.nan, np.float32)
    Y = np.full((3, n, L), np.nan, np.float32)
    H = np.full((n, L // HR_DS), np.nan, np.float32)
    has_hr = np.zeros(n, bool)
    for i, s in enumerate(subs):
        if s in eye_ok:
            o, G[i], Pu[i] = eye_record(e, ses, s, st, L)
            raw[i, :, :len(EYE_BIN)] = o
        if s in eeg_ok:
            o, Y[:, i] = eeg_record(p_eeg[s], W, L)
            raw[i, :, len(EYE_BIN):len(EYE_BIN) + len(EEG_BIN)] = o
        if s in hr_ok:
            o, h = hr_record(e, ses, s, st, L)
            raw[i, :, len(EYE_BIN) + len(EEG_BIN):] = o
            H[i] = h
            has_hr[i] = not np.isnan(h).all()
    return {"exp": e, "ses": ses, "stim": st, "video": VIDEO[e][st], "subs": subs,
            "has_eye": np.array([s in eye_ok for s in subs]),
            "has_eeg": np.array([s in eeg_ok for s in subs]), "has_hr": has_hr,
            "nb": nb, "raw": raw.astype(np.float32), "G": G, "Pu": Pu, "Y": Y, "H": H}


def pairwise_corr_bins(S, spb):
    n = S.shape[0]
    nb = S.shape[1] // spb
    Z = S[:, :nb * spb].reshape(n, nb, spb).astype(np.float64)
    Z = Z - Z.mean(-1, keepdims=True)
    sd = Z.std(-1, keepdims=True)
    Z = np.nan_to_num(Z / np.where(sd > 1e-12, sd, np.nan), nan=0.0)
    valid = (sd[..., 0] > 1e-12) & ~np.isnan(sd[..., 0])
    C = np.einsum("ibt,jbt->bij", Z, Z) / spb
    C[~(valid.T[:, :, None] & valid.T[:, None, :])] = np.nan
    return C.astype(np.float32)


def pairwise_dist_bins(G, spb):
    n = G.shape[0]
    nb = G.shape[1] // spb
    Gb = G[:, :nb * spb].reshape(n, nb, spb, 2)
    D = np.full((nb, n, n), np.nan, np.float32)
    for b in range(nb):
        x = Gb[:, b]
        D[b] = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1)).mean(-1)
    return D


def pairwise_kernel_bins(G, spb, sigmas=GAZE_SIGMAS):
    """Gaze-consensus density: per bin, mean over samples of a Gaussian kernel of
    the gaze distance between two viewers.  Averaging over reference viewers gives the
    kernel density of a learner's gaze under the reference viewers' gaze distribution
    (cf. normalised scanpath saliency / attentional synchrony)."""
    n = G.shape[0]
    nb = G.shape[1] // spb
    Gb = G[:, :nb * spb].reshape(n, nb, spb, 2).astype(np.float64)
    K = np.full((len(sigmas), nb, n, n), np.nan, np.float32)
    for b in range(nb):
        x = Gb[:, b]
        d2 = ((x[:, None] - x[None]) ** 2).sum(-1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for si, s in enumerate(sigmas):
                K[si, b] = np.nanmean(np.exp(-d2 / (2 * s * s)), -1)
    return K


def pairwise_lagcorr_bins(G, spb, lags=LAGS_S, fs=FS // EYE_DS):
    """Lag-tolerant gaze ISC: per bin, maximum over lags of the correlation between
    one viewer's gaze and another viewer's lagged gaze (horizontal and vertical averaged).
    The lag set is symmetric, so the matrix is (approximately) symmetric."""
    n = G.shape[0]
    nb = G.shape[1] // spb

    def zb(S):
        Z = S[:, :nb * spb].reshape(n, nb, spb).astype(np.float64)
        Z = Z - Z.mean(-1, keepdims=True)
        sd = Z.std(-1, keepdims=True)
        ok = (sd[..., 0] > 1e-12) & ~np.isnan(sd[..., 0])
        return np.nan_to_num(Z / np.where(sd > 1e-12, sd, np.nan)), ok
    best = np.full((nb, n, n), -np.inf)
    valid = None
    for s in lags:
        sh = int(round(s * fs))
        C = 0
        for a in range(2):
            S = G[..., a].astype(np.float64)
            Ss = np.pad(S, ((0, 0), (max(sh, 0), max(-sh, 0))), mode="edge")
            Ss = Ss[:, :S.shape[1]] if sh >= 0 else Ss[:, -sh:]
            Z, ok = zb(S)
            Zs, oks = zb(Ss)
            C = C + np.einsum("ibt,jbt->bij", Z, Zs) / spb / 2
            v = ok.T[:, :, None] & oks.T[:, None, :]
            valid = v if valid is None else valid & v
        best = np.maximum(best, C)
    best[~valid] = np.nan
    return best.astype(np.float32)


def window_bins(nb):
    return [min(nb, 15 // BIN_S), max(1, int(round(0.25 * nb))), int(round(0.5 * nb)),
            int(round(0.75 * nb)), nb]


def video_pairs(video, cells):
    """Pairwise per-bin matrices across ALL labelled recordings of one video
    (all experiments), so that any reference group can be formed later."""
    cs = [c for c in cells if c["video"] == video]
    nb = min(c["nb"] for c in cs)
    recs = [(c["exp"], s) for c in cs for s in c["subs"]]
    T32 = nb * SPB // EYE_DS
    G = np.concatenate([c["G"][:, :T32] for c in cs], 0)
    Pu = np.concatenate([c["Pu"][:, :T32] for c in cs], 0)
    Y = np.concatenate([c["Y"][:, :, :nb * SPB] for c in cs], 1)
    H = np.concatenate([c["H"][:, :nb * SPB // HR_DS] for c in cs], 0)
    spb_e = SPB // EYE_DS
    pairs = np.concatenate([np.stack([pairwise_corr_bins(G[..., 0], spb_e), pairwise_corr_bins(G[..., 1], spb_e),
                                      pairwise_corr_bins(Pu, spb_e), pairwise_dist_bins(G, spb_e),
                                      pairwise_corr_bins(Y[0], SPB), pairwise_corr_bins(Y[1], SPB),
                                      pairwise_corr_bins(Y[2], SPB)]),
                            pairwise_kernel_bins(G, spb_e),
                            pairwise_lagcorr_bins(G, spb_e)[None]])
    # heart-rate synchrony over cumulative windows (too slow a signal for 5-s bins)
    ks = window_bins(nb)
    hrw = np.full((len(ks), len(recs), len(recs)), np.nan, np.float32)
    spw = BIN_S * FS // HR_DS
    for wi, k in enumerate(ks):
        X = H[:, :k * spw].astype(float)
        X = X - X.mean(1, keepdims=True)
        sd = X.std(1, keepdims=True)
        ok = (sd[:, 0] > 1e-6) & ~np.isnan(sd[:, 0])
        Z = np.nan_to_num(X / np.where(sd > 1e-6, sd, np.nan))
        C = Z @ Z.T / X.shape[1]
        C[~(ok[:, None] & ok[None])] = np.nan
        hrw[wi] = C
    raw = {(c["exp"], s): c["raw"][i, :nb] for c in cs for i, s in enumerate(c["subs"])}
    return {"video": video, "nb": nb, "recs": recs, "pairs": pairs, "hr_win": hrw, "raw": raw}


def run_extraction(W, scores, exps=LABELLED_EXPS, tag="main"):
    """Extract cells for experiments `exps`; per-video pairwise matrices are built
    across exactly these cells (tag keeps separate caches, e.g. the Exp 2 sealed set)."""
    jobs = []
    for e in exps:
        ses = QUIZ_SESSION[e]
        for st in VIDEO[e]:
            subs = sorted(scores.query("exp==@e and stim==@st")["sub"].unique())
            if subs:                       # Exp 4 stim 4-6 were never tested
                jobs.append((os.path.join(CACHE, f"cell_E{e}_stim{st}.pkl"), e, ses, st, subs))
    todo = [j for j in jobs if FORCE or not os.path.exists(j[0])]
    if todo:
        log(f"Section 4: extracting {len(todo)} cells")

        def work(p, e, ses, st, subs):
            with open(p, "wb") as fh:
                pickle.dump(extract_cell(e, ses, st, subs, W), fh, protocol=4)
        Parallel(n_jobs=min(N_JOBS, 8))(delayed(work)(*j) for j in todo)
    vids = sorted({VIDEO[j[1]][j[3]] for j in jobs})
    vp = os.path.join(CACHE, f"{tag}_video_pairs.pkl")
    if os.path.exists(vp) and not FORCE and not todo:
        with open(vp, "rb") as fh:
            return pickle.load(fh)
    log("Section 4: per-video pairwise matrices across cohorts")
    cells = []
    for j in jobs:
        with open(j[0], "rb") as fh:
            cells.append(pickle.load(fh))
    meta = [{k: c[k] for k in ("exp", "stim", "video", "subs", "has_eye", "has_eeg", "has_hr", "nb")}
            for c in cells]
    vlist = Parallel(n_jobs=min(N_JOBS, 6))(delayed(video_pairs)(v, cells) for v in vids)
    vdata = {"videos": {d["video"]: d for d in vlist}, "cells": meta}
    del cells
    with open(vp, "wb") as fh:
        pickle.dump(vdata, fh, protocol=4)
    return vdata


# %% EEG spatial covariance on the log-Euclidean Riemannian manifold
_RIEM_SOS = {b: signal.butter(4, f, btype="bandpass", fs=FS, output="sos") for b, f in RIEM_BANDS.items()}
_TRI = np.triu_indices(64)
_TRI_W = np.where(_TRI[0] == _TRI[1], 1.0, np.sqrt(2.0))      # isometric vectorisation


def spd_log_vec(C):
    """Matrix logarithm of an SPD matrix, vectorised (upper triangle, off-diagonal x sqrt 2),
    so that Euclidean distances between vectors equal log-Euclidean distances."""
    w, V = np.linalg.eigh(C)
    L = (V * np.log(np.maximum(w, 1e-12))) @ V.T
    return (L[_TRI] * _TRI_W).astype(np.float32)


def riem_record(path, nb):
    """Band-limited covariance of 64-channel EEG over each cumulative window (shrunk
    towards the scaled identity), mapped to the tangent space at the identity by the
    matrix logarithm.  Returns (windows, bands, 2080)."""
    X = load_eeg(path, nb * SPB)
    ks = window_bins(nb)
    out = np.zeros((len(WINDOWS), len(RIEM_BANDS), N_TRI), np.float32)
    for bi, b in enumerate(RIEM_BANDS):
        Xb = signal.sosfiltfilt(_RIEM_SOS[b], X, axis=1)[:, :nb * SPB].reshape(64, nb, SPB)
        cum = np.cumsum(np.einsum("cbt,dbt->bcd", Xb, Xb), 0)
        for wi, k in enumerate(ks):
            C = cum[k - 1] / (k * SPB)
            C = (1 - RIEM_SHRINK) * C + RIEM_SHRINK * np.trace(C) / 64 * np.eye(64)
            out[wi, bi] = spd_log_vec(C)
    return out


def run_riemann(vdata, tag="main"):
    """Covariance features for every labelled recording with EEG, windows aligned to the
    per-video bins used for all other features."""
    p = os.path.join(CACHE, f"{tag}_riemann.pkl")
    if os.path.exists(p) and not FORCE:
        with open(p, "rb") as fh:
            return pickle.load(fh)
    log("Section 4a: EEG covariance (log-Euclidean) features")
    jobs = []
    for c in vdata["cells"]:
        nb = vdata["videos"][c["video"]]["nb"]
        for s, he in zip(c["subs"], c["has_eeg"]):
            if he:
                jobs.append(((c["exp"], s, c["video"]),
                             deriv_path(c["exp"], QUIZ_SESSION[c["exp"]], s, c["stim"], "eeg", "eeg", "bdf"), nb))
    out = Parallel(n_jobs=min(N_JOBS, 12))(delayed(riem_record)(pth, nb) for _, pth, nb in jobs)
    riem = {k: o for (k, _, _), o in zip(jobs, out)}
    with open(p, "wb") as fh:
        pickle.dump(riem, fh, protocol=4)
    return riem


# %% Construct validity: synchrony under attention vs. distraction
def validity_cell(e, ses, st, W):
    res = {}
    fe = sorted(glob.glob(deriv_path(e, ses, "sub-*", st, "eeg", "eeg", "bdf")))
    fy = sorted(glob.glob(deriv_path(e, ses, "sub-*", st, "eyetrack", "gaze_visualangle_eyetrack")))
    fh = sorted(glob.glob(deriv_path(e, ses, "sub-*", st, "beh", "heartrate")))
    sid = lambda f: re.search(r"(sub-\d+)", os.path.basename(f))[1]
    if e == 3 and fe:
        L = min(bdf_length(f) for f in fe)
        Y = np.stack([(W.T @ load_eeg(f, L))[0] for f in fe])
        C = np.nanmean(pairwise_corr_bins(Y, SPB), 0)
        np.fill_diagonal(C, np.nan)
        res["isc_eeg1"] = dict(zip(map(sid, fe), np.nanmean(C, 1)))
    if e == 1 and fy:
        gs = [read_cont(f)[:, 2:4] for f in fy]
        L = min(len(g) for g in gs) // SPB * SPB
        G = np.stack([g[:L].reshape(-1, EYE_DS, 2).mean(1) for g in gs])
        C = (np.nanmean(pairwise_corr_bins(G[..., 0], SPB // EYE_DS), 0)
             + np.nanmean(pairwise_corr_bins(G[..., 1], SPB // EYE_DS), 0)) / 2
        np.fill_diagonal(C, np.nan)
        res["isc_gaze"] = dict(zip(map(sid, fy), np.nanmean(C, 1)))
    if e == 3 and fh:
        hs = [read_cont(f)[:, 0] for f in fh]
        L = min(len(h) for h in hs) // HR_DS * HR_DS
        X = np.stack([h[:L].reshape(-1, HR_DS).mean(1) for h in hs])
        X = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)
        C = X @ X.T / X.shape[1]
        np.fill_diagonal(C, np.nan)
        res["isc_hr"] = dict(zip(map(sid, fh), np.nanmean(C, 1)))
    return e, ses, st, res


def run_validity(W):
    p = os.path.join(TAB, "validity_attend_vs_distract.csv")
    if os.path.exists(p) and not FORCE:
        return pd.read_csv(p)
    log("Section 4b: synchrony under attention vs distraction")
    jobs = [(1, s, st) for s in (1, 2) for st in VIDEO[1]] + [(3, s, st) for s in (1, 2) for st in VIDEO[3]]
    out = Parallel(n_jobs=min(N_JOBS, 12))(delayed(validity_cell)(e, s, st, W) for e, s, st in jobs)
    df = pd.DataFrame([{"exp": e, "ses": s, "stim": st, "sub": sub, "feature": f, "isc": v}
                       for e, s, st, res in out for f, d in res.items() for sub, v in d.items()])
    rows = []
    for (e, f), g in df.groupby(["exp", "feature"]):
        m = g.groupby(["sub", "ses"])["isc"].mean().unstack().dropna()
        t, pv = stats.ttest_rel(m[1], m[2])
        rows.append({"exp": e, "feature": f, "n": len(m), "attend_mean": m[1].mean(),
                     "distract_mean": m[2].mean(), "t": t, "p": pv,
                     "cohen_dz": (m[1] - m[2]).mean() / (m[1] - m[2]).std(ddof=1)})
    res = pd.DataFrame(rows)
    res.to_csv(p, index=False)
    df.to_csv(os.path.join(TAB, "validity_isc_per_subject.csv"), index=False)
    log(res.round(4).to_string())
    return res


# %% Analysis datasets, hold-out assignment, targets
def load_traits():
    recs = []
    for e in (1, 2, 3, 4, 5):
        part = pd.read_csv(dpath(e, "participants.tsv"), sep="\t", na_values=["n/a"])
        t = pd.DataFrame({"sub": part["participant_id"], "exp": e,
                          "age": pd.to_numeric(part["Age"], errors="coerce"),
                          "sex_f": (part["Sex"].astype(str).str.lower().str.startswith("f")).astype(float),
                          "gpa": pd.to_numeric(part["GPA"], errors="coerce").clip(upper=4.0)})
        dsp = dpath(e, "phenotype", "digit_span_scores.tsv")
        if os.path.exists(dsp):
            ds = pd.read_csv(dsp, sep="\t", na_values=["n/a"])
            asrs = pd.read_csv(dpath(e, "phenotype", "asrs_questionnaire.tsv"), sep="\t", na_values=["n/a"])
            t = t.merge(ds[["participant_id", "score"]].rename(
                columns={"participant_id": "sub", "score": "digit_span"}), how="left", on="sub")
            t = t.merge(asrs[["participant_id", "inattention_subscore", "hyperactivity_subscore"]].rename(
                columns={"participant_id": "sub", "inattention_subscore": "asrs_inatt",
                         "hyperactivity_subscore": "asrs_hyper"}), how="left", on="sub")
        recs.append(t)
    t = pd.concat(recs, ignore_index=True)
    t["pid"] = "E" + t["exp"].astype(str) + "-" + t["sub"]
    return t


def assign_holdout(scores):
    """Locked confirmation hold-out: 30 % of participants per development experiment."""
    rng = np.random.default_rng(SEED + 7)
    hold = set()
    for e in DEV_EXPS:
        p = np.array(sorted(scores[scores["exp"] == e]["sub"].unique()))
        k = int(round(HOLDOUT_FRAC * len(p)))
        hold |= {f"E{e}-{s}" for s in rng.choice(p, k, replace=False)}
    return hold


def zscore_cells(y, cell, idx=None, apply_all=False):
    """Within-cell z-score using statistics of rows idx (default: all non-NaN).
    apply_all=True standardises every row of the cell with those statistics."""
    y = np.asarray(y, float)
    out = np.full(len(y), np.nan)
    use = np.zeros(len(y), bool)
    use[np.arange(len(y)) if idx is None else idx] = True
    use &= ~np.isnan(y)
    for c in np.unique(cell):
        m = (cell == c) & use
        if m.sum() < 3:
            continue
        mu, sd = y[m].mean(), y[m].std(ddof=1)
        tgt = (cell == c) if apply_all else m
        out[tgt] = (y[tgt] - mu) / (sd if sd > 0 else 1)
    return out


class Dataset:
    """Rows = (learner, video) recordings.  Development, hold-out and Exp 5 rows are
    kept together; every analysis declares which rows are available to it."""

    def __init__(self, name, vdata, scores, traits, holdout, need, riem=None):
        self.name, self.need = name, need
        rows = []
        for c in vdata["cells"]:
            v = vdata["videos"][c["video"]]
            vi = {r: i for i, r in enumerate(v["recs"])}
            sc = scores[(scores["exp"] == c["exp"]) & (scores["stim"] == c["stim"])].set_index("sub")
            for i, s in enumerate(c["subs"]):
                if s not in sc.index:
                    continue
                ok = {"eye": c["has_eye"][i], "eeg": c["has_eeg"][i], "hr": c["has_hr"][i]}
                if not all(ok[m] for m in need):
                    continue
                pid = f"E{c['exp']}-{s}"
                role = ("seal" if c["exp"] == 2 else "ext" if c["exp"] == 5
                        else "hold" if pid in holdout else "dev")
                rows.append({"exp": c["exp"], "sub": s, "pid": pid, "stim": c["stim"],
                             "video": c["video"], "vidx": vi[(c["exp"], s)],
                             "cell": f"E{c['exp']}-{c['video']}",
                             # Exp 2 is the sealed test cohort: its labels are never read here
                             "y": np.nan if role == "seal" else sc.loc[s, "y"],
                             "domain": sc.loc[s, "domain"] if "domain" in sc else np.nan,
                             "role": role})
        r = pd.DataFrame(rows)
        r = r.merge(traits[["pid"] + TRAITS_MM], how="left", on="pid")
        # Descriptive standardisation and at-risk labels are defined WITHIN each evaluated
        # group (cell x role): no outcome statistic crosses evaluation populations.  These
        # columns are used only for descriptive analyses (mixed models, within/between
        # decomposition) and for the evaluation-only at-risk definition; the primary
        # metric (within-cell r) needs no standardisation of outcomes at all.
        grp = (r["cell"] + "|" + r["role"]).values
        r["yz"] = zscore_cells(r["y"].values, grp)
        pr = pd.Series(r["y"].values).groupby(grp).rank(pct=True, method="average")
        r["risk"] = np.where(r["y"].isna(), np.nan, (pr <= 1 / 3).astype(float))
        self.rows = r
        self.videos = {v: {"nb": d["nb"], "k": window_bins(d["nb"]), "pairs": d["pairs"],
                           "hr_win": d["hr_win"], "raw": d["raw"], "recs": d["recs"]}
                       for v, d in vdata["videos"].items()}
        self._window_features()
        # per-bin synchrony (gaze: mean of x/y ISC; EEG: component 1) for dynamics features
        self.PB = {v: {"gaze": ((d["pairs"][0] + d["pairs"][1]) / 2).astype(np.float32),
                       "eeg": d["pairs"][4].astype(np.float32)} for v, d in self.videos.items()}
        # log-Euclidean EEG covariance coordinates (windows x rows x bands x 2080)
        self.RIEM = None
        if riem is not None and "eeg" in need:
            self.RIEM = np.full((len(WINDOWS), len(r), len(RIEM_BANDS), N_TRI), np.nan, np.float32)
            for i in range(len(r)):
                key = (int(r["exp"].iat[i]), r["sub"].iat[i], r["video"].iat[i])
                if key in riem:
                    self.RIEM[:, i] = riem[key]

    @staticmethod
    def _aggregate(R, T):
        """R: (n, k, RAW_BIN) bins -> window features (n, RAW_WIN)."""
        s = lambda nm: R[:, :, RI[nm]].sum(1)
        n, k = R.shape[:2]
        f = {"blink_rate": s("blink_n") / T * 60,
             "blink_dur": np.where(s("blink_n") > 0, s("blink_dur") / s("blink_n"), np.nan),
             "fix_rate": s("fix_n") / T,
             "fix_dur": np.where(s("fix_n") > 0, s("fix_dur") / s("fix_n"), np.nan),
             "sacc_rate": s("sacc_n") / T,
             "sacc_amp": np.where(s("sacc_n") > 0, s("sacc_amp") / s("sacc_n"), np.nan),
             "gaze_sd": R[:, :, RI["gaze_sd"]].mean(1),
             "track_loss": R[:, :, RI["track_loss"]].mean(1),
             "pupil_mean": R[:, :, RI["pupil_mean"]].mean(1),
             "pupil_sd": R[:, :, RI["pupil_sd"]].mean(1),
             "pupil_slow_sd": R[:, :, RI["pupil_mean"]].std(1) if k > 1 else np.full(n, np.nan)}
        for r in REGIONS:
            tot = s(f"pow_total_{r}")
            for b in ["delta", "theta", "alpha", "beta"]:
                f[f"rel_{b}_{r}"] = np.log10(s(f"pow_{b}_{r}") / tot)
        hn = s("hr_n")
        mu = np.where(hn > 0, s("hr_sum") / np.maximum(hn, 1), np.nan)
        f["hr_mean"] = mu
        f["hr_sd"] = np.sqrt(np.clip(np.where(hn > 0, s("hr_sq") / np.maximum(hn, 1), np.nan) - mu ** 2,
                                     0, None))
        f["rmssd"] = np.where(s("rr_n") > 2, np.sqrt(s("rr_sq") / np.maximum(s("rr_n"), 1)), np.nan)
        return np.column_stack([f[x] for x in RAW_WIN])

    def _window_features(self):
        r = self.rows
        self.F = np.full((len(WINDOWS), len(r), len(RAW_WIN)), np.nan)
        self.PW = {}
        for v, d in self.videos.items():
            m = np.where(r["video"] == v)[0]
            if not len(m):
                continue
            R = np.stack([d["raw"][(r["exp"].iat[i], r["sub"].iat[i])] for i in m]).astype(float)
            P = np.full((len(WINDOWS), len(PAIR_SIGNALS)) + d["pairs"].shape[2:], np.nan, np.float32)
            for wi, k in enumerate(d["k"]):
                with np.errstate(invalid="ignore", divide="ignore"):
                    self.F[wi, m] = self._aggregate(R[:, :k], k * BIN_S)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    pm = np.nanmean(d["pairs"][:, :k], axis=1)
                P[wi, :7] = pm[:7]
                P[wi, 7] = d["hr_win"][wi]
                P[wi, 8:] = pm[7:]
            self.PW[v] = P

    def segment_features(self, f0, f1):
        """Features over the [f0, f1) fraction of each video (used for reliability)."""
        r = self.rows
        F = np.full((len(r), len(RAW_WIN)), np.nan)
        PW = {}
        for v, d in self.videos.items():
            m = np.where(r["video"] == v)[0]
            if not len(m):
                continue
            a, b = int(f0 * d["nb"]), int(f1 * d["nb"])
            R = np.stack([d["raw"][(r["exp"].iat[i], r["sub"].iat[i])][a:b] for i in m]).astype(float)
            with np.errstate(invalid="ignore", divide="ignore"):
                F[m] = self._aggregate(R, (b - a) * BIN_S)
            P = np.full((len(PAIR_SIGNALS),) + d["pairs"].shape[2:], np.nan, np.float32)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                pm = np.nanmean(d["pairs"][:, a:b], axis=1)
            P[:7], P[8:] = pm[:7], pm[7:]
            PW[v] = P
        return F, PW

    def window_segment_features(self, wi, half):
        """Features over the first (half=0) or second (half=1) half of window wi, used for
        split-half reliability as a function of observation time."""
        r = self.rows
        F = np.full((len(r), len(RAW_WIN)), np.nan)
        PW = {}
        for v, d in self.videos.items():
            m = np.where(r["video"] == v)[0]
            if not len(m):
                continue
            k = d["k"][wi]
            h = max(1, k // 2)
            a, b = (0, h) if half == 0 else (h, k)
            if b <= a:
                continue
            R = np.stack([d["raw"][(r["exp"].iat[i], r["sub"].iat[i])][a:b] for i in m]).astype(float)
            with np.errstate(invalid="ignore", divide="ignore"):
                F[m] = self._aggregate(R, (b - a) * BIN_S)
            P = np.full((len(PAIR_SIGNALS),) + d["pairs"].shape[2:], np.nan, np.float32)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                pm = np.nanmean(d["pairs"][:, a:b], axis=1)
            P[:7], P[8:] = pm[:7], pm[7:]
            PW[v] = P
        return F, PW

    def light(self):
        d = Dataset.__new__(Dataset)
        d.name, d.need, d.rows, d.F, d.PW = self.name, self.need, self.rows, self.F, self.PW
        d.PB, d.RIEM = self.PB, self.RIEM
        d.SAL = getattr(self, "SAL", None)
        d.videos = {v: {"nb": x["nb"], "k": x["k"]} for v, x in self.videos.items()}
        return d


# %% Fold-aware feature construction (reference groups never contain test rows)
def reference_rows(ds, cell_rows, test_mask, avail, policy="cell", ref_size=None, rng=None):
    """Reference viewers for a cell: unlabelled recordings of the same video that are
    available to the analysis and are not test rows.
    'cell'          same experiment and video (default);
    'other_cohort'  same video, other experiments (non-adaptive; test cells only)."""
    r = ds.rows
    if policy == "other_cohort" and test_mask[cell_rows].any():
        v, c = r["video"].values[cell_rows[0]], r["cell"].values[cell_rows[0]]
        oth = np.where((r["video"].values == v) & (r["cell"].values != c) & avail & ~test_mask)[0]
        if len(oth) >= MIN_REF:
            return oth
    cand = cell_rows[avail[cell_rows] & ~test_mask[cell_rows]]
    if len(cand) < MIN_REF:           # no unlabelled non-test viewers: leave-self-out
        return cell_rows[avail[cell_rows]]           # within the cohort (inputs only)
    if ref_size is not None and len(cand) > ref_size:
        cand = np.sort(rng.choice(cand, ref_size, replace=False))
    return cand


def sync_dynamics(B, k, vu, vR, u, R, inR):
    """Synchrony dynamics from the 5-s ISC time course against the reference viewers:
    'low'   share of bins in which the learner's ISC is below the reference viewers' 25th
            percentile for that bin (episodes of low synchrony);
    'slope' least-squares slope of ISC over the window (per minute; >= 3 bins);
    'sd'    SD of ISC over bins (>= 2 bins)."""
    sub = B[:k][:, vu][:, :, vR].astype(np.float64)
    sub[:, u[:, None] == R[None, :]] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        c = np.nanmean(sub, 2)                                   # (k, |u|)
        q = np.nanpercentile(c[:, inR], 25, axis=1)[:, None]
        ok = ~np.isnan(c) & ~np.isnan(q)
        low = np.where(ok.sum(0) > 0, ((c < q) & ok).sum(0) / np.maximum(ok.sum(0), 1), np.nan)
        sd = np.nanstd(c, 0) if k >= 2 else np.full(len(u), np.nan)
    slope = np.full(len(u), np.nan)
    if k >= 3:
        t = np.arange(k) * BIN_S / 60.0
        for j in range(len(u)):
            m = ok[:, j]
            if m.sum() >= 3:
                slope[j] = np.polyfit(t[m], c[m, j], 1)[0]
    return {"low": low, "slope": slope, "sd": sd}


def build_X(ds, wi, test_mask, avail, feats, mode="dg", policy="cell", ref_size=None,
            rng=None, F=None, PW=None, ref_mode="both"):
    """Features for all available rows.  mode 'dg': stimulus-referenced robust
    normalisation against the reference viewers; 'conv': raw (global scaling is
    fit on training rows inside the model).  ref_size subsamples the reference group for
    synchrony and normalisation ('both'), for synchrony only ('sync') or for normalisation
    only ('norm'); the other role then uses all available reference viewers."""
    r = ds.rows
    segment = F is not None
    F = ds.F[wi] if F is None else F
    PW = {v: P[wi] for v, P in ds.PW.items()} if PW is None else PW
    nf = sum(len(RIEM_BANDS) * N_TRI if f == RIEM_TS else 1 for f in feats)
    X = np.full((len(r), nf), np.nan)
    vidx, cellv = r["vidx"].values, r["cell"].values
    for c in np.unique(cellv[avail]):
        g = np.where((cellv == c) & avail)[0]
        R = reference_rows(ds, g, test_mask, avail, policy, ref_size, rng)
        Rn = R                                        # reference rows for normalisation
        if ref_size is not None and ref_mode != "both":
            R_all = reference_rows(ds, g, test_mask, avail, policy, None, rng)
            R, Rn = (R, R_all) if ref_mode == "sync" else (R_all, R)
        u = np.union1d(g, np.union1d(R, Rn))
        inR = np.isin(u, R)
        v = r["video"].values[g[0]]
        P = PW[v]
        cols = []
        dyn = {}
        for f in feats:
            if f in RAW_IDX:
                cols.append(F[u, RAW_IDX[f]])
            elif f in ISC_DEF:
                M = np.mean([P[SIG_IDX[s]] for s in ISC_DEF[f]], axis=0).astype(float)
                sub = M[np.ix_(vidx[u], vidx[R])]
                sub[u[:, None] == R[None, :]] = np.nan          # never correlate with self
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    col = np.nanmean(sub, 1)
                cols.append(np.log(np.maximum(col, 1e-8)) if f in LOG_FEATS else col)
            elif f.startswith("dyn_"):
                sig = DYN_DEF[f.rsplit("_", 1)[0]]
                if segment:
                    cols.append(np.full(len(u), np.nan))
                    continue
                if sig not in dyn:
                    dyn[sig] = sync_dynamics(ds.PB[v][sig], ds.videos[v]["k"][wi], vidx[u], vidx[R], u, R, inR)
                cols.append(dyn[sig][f.rsplit("_", 1)[1]])
            elif f == "isc_sal":                       # synchrony with the saliency model (no viewers)
                SAL = getattr(ds, "SAL", None)
                cols.append(SAL[wi, u] if SAL is not None and not segment else np.full(len(u), np.nan))
            elif f.startswith("eeg_typ_") or f == RIEM_TS:
                if ds.RIEM is None or segment:
                    cols.append(np.full((len(u), len(RIEM_BANDS) * N_TRI) if f == RIEM_TS else len(u), np.nan))
                    continue
                L = ds.RIEM[wi, u].astype(np.float64)            # (|u|, bands, 2080)
                Ls = np.nansum(L[inR], 0)
                nR = (~np.isnan(L[inR, 0, 0])).sum()
                # log-Euclidean mean of the reference viewers; leave-self-out for references
                mu = np.where(inR[:, None, None], (Ls[None] - np.nan_to_num(L)) / max(nR - 1, 1), Ls[None] / max(nR, 1))
                if f == RIEM_TS:
                    cols.append((L - mu if mode == "dg" else L).reshape(len(u), -1))
                else:
                    b = list(RIEM_BANDS).index(f.split("_")[-1])
                    cols.append(np.sqrt(np.sum((L[:, b] - mu[:, b]) ** 2, -1)))
            else:
                cols.append(r[f].values[u].astype(float))
        Xu = np.column_stack(cols)
        if mode == "dg":
            inR = np.isin(u, Rn)
            med = np.nanmedian(Xu[inR], 0)
            mad = 1.4826 * np.nanmedian(np.abs(Xu[inR] - med), 0)
            sd = np.nanstd(Xu[inR], 0)
            s = np.where(mad > 1e-12, mad, sd)
            Xu = np.clip((Xu - med) / np.where(s > 1e-12, s, np.nan), -CLIP_Z, CLIP_Z)
        X[g] = Xu[np.isin(u, g)]
    if mode == "self":
        X = self_referenced(X, r["pid"].values, avail)
    return X


def self_referenced(X, pid, avail):
    """Reference-free normalisation (exploratory): the robust z-score of the stimulus-referenced
    mode, computed from the same learner's recordings of OTHER videos instead of from other
    viewers of the same video (inputs only; median/MAD, SD if MAD = 0; clipped at +-CLIP_Z).
    Needs at least two other recordings of the learner; presentation order is not in the
    dataset, so 'other' includes videos watched later."""
    out = np.full(X.shape, np.nan)
    for p in np.unique(pid[avail]):
        idx = np.where((pid == p) & avail)[0]
        if len(idx) < 3:
            continue
        for i in idx:
            o = X[idx[idx != i]]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(o, 0)
                mad = 1.4826 * np.nanmedian(np.abs(o - med), 0)
                sd = np.nanstd(o, 0)
            sc = np.where(mad > 1e-12, mad, sd)
            with np.errstate(invalid="ignore", divide="ignore"):
                out[i] = np.clip((X[i] - med) / np.where(sc > 1e-12, sc, np.nan), -CLIP_Z, CLIP_Z)
    return out


# %% Models
def _prep(Xtr, Xte):
    med = np.nanmedian(Xtr, 0)
    med = np.where(np.isnan(med), 0, med)
    Xtr = np.where(np.isnan(Xtr), med, Xtr)
    Xte = np.where(np.isnan(Xte), med, Xte)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd > 1e-12, sd, 1)
    return (np.clip((Xtr - mu) / sd, -CLIP_Z, CLIP_Z), np.clip((Xte - mu) / sd, -CLIP_Z, CLIP_Z))


def ridge_path(X, y, Xn, alphas=ALPHAS):
    xm, ym = X.mean(0), y.mean()
    U, s, Vt = np.linalg.svd(X - xm, full_matrices=False)
    d = s[None] / (s[None] ** 2 + alphas[:, None])
    return (Xn - xm) @ (Vt.T @ (d * (U.T @ (y - ym))[None]).T) + ym


def group_folds(groups, k, seed):
    u = np.unique(groups)
    f = dict(zip(np.random.default_rng(seed).permutation(u), np.arange(len(u)) % k))
    return np.array([f[g] for g in groups])


def ridge_fit_predict(Xtr, ytr, gtr, Xte, seed=SEED, **kw):
    """Ridge; imputation, scaling and alpha (inner learner-grouped 5-fold) fit on train only."""
    Xtr, Xte = _prep(Xtr, Xte)
    fold = group_folds(gtr, min(5, len(np.unique(gtr))), seed)
    err = np.zeros(len(ALPHAS))
    for k in np.unique(fold):
        a, b = fold != k, fold == k
        err += ((ridge_path(Xtr[a], ytr[a], Xtr[b]) - ytr[b, None]) ** 2).sum(0)
    j = int(np.argmin(err))
    return ridge_path(Xtr, ytr, Xte, ALPHAS[j:j + 1])[:, 0]


def gbm_fit_predict(Xtr, ytr, gtr, Xte, seed=SEED, **kw):
    """Gradient boosting with conservative hyper-parameters fixed a priori (no tuning)."""
    m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.03, max_leaf_nodes=4,
                                      min_samples_leaf=20, l2_regularization=1.0, random_state=seed)
    return m.fit(Xtr, ytr).predict(Xte)


def null_fit_predict(Xtr, ytr, gtr, Xte, seed=SEED, **kw):
    return np.full(len(Xte), ytr.mean())


def logit_fit_predict(Xtr, ytr, gtr, Xte, seed=SEED):
    Xtr, Xte = _prep(Xtr, Xte)
    Cs = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
    fold = group_folds(gtr, min(5, len(np.unique(gtr))), seed)
    ll = []
    for C in Cs:
        s = 0
        for k in np.unique(fold):
            a, b = fold != k, fold == k
            m = LogisticRegression(C=C, max_iter=2000).fit(Xtr[a], ytr[a])
            s += log_loss(ytr[b], m.predict_proba(Xtr[b])[:, 1], labels=[0, 1]) * b.sum()
        ll.append(s)
    return LogisticRegression(C=Cs[int(np.argmin(ll))], max_iter=2000).fit(Xtr, ytr).predict_proba(Xte)[:, 1]


# Additional learners (exploratory; hyper-parameter grids fixed a priori, tuned only by
#      inner learner-grouped CV on training rows)
def _wcell_r_simple(p, y, cells):
    """Within-cell r, Fisher-z averaged (weights n_c - 3): the evaluation metric, used
    as the inner-CV criterion of estimand-aligned learners."""
    num = den = 0.0
    for c in np.unique(cells):
        m = cells == c
        if m.sum() >= 5 and np.std(p[m]) > 1e-12 and np.std(y[m]) > 1e-12:
            num += np.arctanh(np.clip(np.corrcoef(p[m], y[m])[0, 1], -0.999, 0.999)) * (m.sum() - 3)
            den += m.sum() - 3
    return np.tanh(num / den) if den else np.nan


def _rank_pairs(X, y, cells):
    """All within-cell pairs with different outcomes (both orientations)."""
    D, L = [], []
    for c in np.unique(cells):
        idx = np.where(cells == c)[0]
        if len(idx) < 2:
            continue
        i, j = np.triu_indices(len(idx), 1)
        i, j = idx[i], idx[j]
        keep = np.abs(y[i] - y[j]) > 1e-9
        i, j = i[keep], j[keep]
        D.append(X[i] - X[j])
        L.append((y[i] > y[j]).astype(int))
    D, L = np.concatenate(D), np.concatenate(L)
    return np.concatenate([D, -D]), np.concatenate([L, 1 - L])


def rank_fit_predict(Xtr, ytr, gtr, Xte, seed=SEED, ctr=None, C=None, return_hp=False, **kw):
    """Pairwise ranking (RankNet / ranking-SVM type, logistic loss) on within-video pairs:
    the training loss targets the estimand (ordering of learners among viewers of the
    same video).  L2 strength by inner learner-grouped CV maximising within-cell r."""
    Xtr, Xte = _prep(Xtr, Xte)
    if C is None:
        Cs = [0.001, 0.003, 0.01, 0.03, 0.1, 1.0]
        fold = group_folds(gtr, min(5, len(np.unique(gtr))), seed)
        sc = np.zeros(len(Cs))
        for k in np.unique(fold):
            a, b = fold != k, fold == k
            D, L = _rank_pairs(Xtr[a], ytr[a], ctr[a])
            for ci, C_ in enumerate(Cs):
                w = LogisticRegression(C=C_, fit_intercept=False, max_iter=2000).fit(D, L).coef_[0]
                v = _wcell_r_simple(Xtr[b] @ w, ytr[b], ctr[b])
                sc[ci] += 0 if np.isnan(v) else v
        C = Cs[int(np.argmax(sc))]
    D, L = _rank_pairs(Xtr, ytr, ctr)
    w = LogisticRegression(C=C, fit_intercept=False, max_iter=2000).fit(D, L).coef_[0]
    return (Xte @ w, C) if return_hp else Xte @ w


def gp_fit_predict(Xtr, ytr, gtr, Xte, seed=SEED, kernel=None, return_hp=False, **kw):
    """Gaussian-process regression with an ARD squared-exponential kernel plus white noise
    (hyper-parameters by maximising the marginal likelihood on training rows)."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
    Xtr, Xte = _prep(Xtr, Xte)
    p = Xtr.shape[1]
    k = (ConstantKernel(0.3, (1e-3, 10.0)) * RBF(np.full(p, 3.0), (0.3, 300.0))
         + WhiteKernel(0.7, (1e-2, 10.0)))
    gp = GaussianProcessRegressor(k if kernel is None else kernel, normalize_y=True, n_restarts_optimizer=0,
                                  random_state=seed, optimizer="fmin_l_bfgs_b" if kernel is None else None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = gp.fit(Xtr, ytr).predict(Xte)
    return (p, gp.kernel_) if return_hp else p


def _wridge(X, y, w, alpha):
    w = w / w.mean()
    xm, ym = np.average(X, 0, w), np.average(y, weights=w)
    sw = np.sqrt(w)[:, None]
    Xc, yc = (X - xm) * sw, (y - ym) * sw[:, 0]
    b = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ yc)
    return b, ym - xm @ b


def dro_fit_predict(Xtr, ytr, gtr, Xte, seed=SEED, vtr=None, **kw):
    """Group distributionally robust ridge (domain generalisation across videos): the
    penalty is chosen as for ridge, then video weights are updated by exponentiated
    gradient on the per-video loss so that the worst videos dominate (Sagawa et al.);
    coefficients are averaged over iterations."""
    Xp, Xte = _prep(Xtr, Xte)
    fold = group_folds(gtr, min(5, len(np.unique(gtr))), seed)
    err = np.zeros(len(ALPHAS))
    for k in np.unique(fold):
        a, b = fold != k, fold == k
        err += ((ridge_path(Xp[a], ytr[a], Xp[b]) - ytr[b, None]) ** 2).sum(0)
    alpha = ALPHAS[int(np.argmin(err))]
    gu, gi = np.unique(vtr, return_inverse=True)
    ng = np.bincount(gi)
    q = np.full(len(gu), 1 / len(gu))
    B, I = [], []
    for _ in range(30):
        b, c = _wridge(Xp, ytr, q[gi] / ng[gi], alpha)
        loss = np.bincount(gi, (ytr - Xp @ b - c) ** 2) / ng
        q = q * np.exp(0.5 * loss)
        q /= q.sum()
        B.append(b)
        I.append(c)
    return Xte @ np.mean(B, 0) + np.mean(I)


def stack_fit_predict(Xtr, ytr, gtr, Xte, seed=SEED, ctr=None, vtr=None, **kw):
    """Super learner: non-negative least-squares combination of ridge, GP, pairwise
    ranking and gradient boosting, weights from inner learner-grouped out-of-fold
    predictions on training rows only."""
    from scipy.optimize import nnls
    # base learners on the full training set; GP kernel and ranking penalty are tuned once
    # here and held fixed for the inner out-of-fold predictions that set the weights
    p_gp, kern = gp_fit_predict(Xtr, ytr, gtr, Xte, seed, return_hp=True)
    p_rk, C = rank_fit_predict(Xtr, ytr, gtr, Xte, seed, ctr=ctr, return_hp=True)
    P = np.column_stack([ridge_fit_predict(Xtr, ytr, gtr, Xte, seed), p_gp, p_rk,
                         gbm_fit_predict(Xtr, ytr, gtr, Xte, seed)])
    fold = group_folds(gtr, min(5, len(np.unique(gtr))), seed + 1)
    Z = np.zeros((len(ytr), P.shape[1]))
    for k in np.unique(fold):
        a, b = fold != k, fold == k
        Z[b, 0] = ridge_fit_predict(Xtr[a], ytr[a], gtr[a], Xtr[b], seed)
        Z[b, 1] = gp_fit_predict(Xtr[a], ytr[a], gtr[a], Xtr[b], seed, kernel=kern)
        Z[b, 2] = rank_fit_predict(Xtr[a], ytr[a], gtr[a], Xtr[b], seed, ctr=ctr[a], C=C)
        Z[b, 3] = gbm_fit_predict(Xtr[a], ytr[a], gtr[a], Xtr[b], seed)
    sd = Z.std(0)
    sd = np.where(sd > 1e-12, sd, 1)
    w, _ = nnls(Z / sd, ytr)
    w = w / sd if w.sum() > 0 else np.full(P.shape[1], 1 / P.shape[1])
    return P @ w


MODELS = {"ridge": ridge_fit_predict, "gbm": gbm_fit_predict, "null": null_fit_predict,
          "rank": rank_fit_predict, "gp": gp_fit_predict, "dro": dro_fit_predict,
          "stack": stack_fit_predict}
MODEL_LABEL = {"ridge": "Ridge", "gbm": "Gradient boosting", "rank": "Pairwise ranking",
               "gp": "Gaussian process (ARD)", "dro": "Group-DRO ridge", "stack": "Stacked super learner",
               "rocket": "ROCKET + ridge", "cnn": "Temporal CNN"}


# extended feature sets (exploratory) and the feature sets on which additional learners are compared
EXT_SETS = {
    "EYE": {"Eye + extended features": EYE_ALL + EYE_NEW, "Extended eye features only": EYE_NEW,
            "Gaze-consensus density only": EYE_DENS, "Lag-tolerant gaze ISC only": ["isc_gaze_lag"],
            "Gaze synchrony dynamics only": EYE_DYN},
    "MM": {"EEG Riemannian tangent space": [RIEM_TS], "EEG neural typicality": EEG_TYP,
           "EEG synchrony + typicality + dynamics": EEG_SYNC + EEG_TYP + EEG_DYN,
           "EEG + extended EEG features": EEG_ALL + EEG_TYP + EEG_DYN,
           "Eye + extended features": EYE_ALL + EYE_NEW,
           "All + extended features": EYE_ALL + EEG_ALL + HR_ALL + EYE_NEW + EEG_TYP + EEG_DYN,
           "All + extended features + tangent space": EYE_ALL + EEG_ALL + HR_ALL + EYE_NEW + EEG_TYP + EEG_DYN + [RIEM_TS]}}
# older names of the extended feature sets in the cached predictions
FEATURE_SET_ALIASES = {"Eye + v4 features": "Eye + extended features",
                       "v4 eye features only": "Extended eye features only",
                       "EEG + v4 EEG features": "EEG + extended EEG features",
                       "All + v4 features": "All + extended features",
                       "All + v4 features + tangent space": "All + extended features + tangent space"}
EXT_MODEL_SETS = [("EYE", "Eye"), ("EYE", "Eye + extended features"), ("MM", "All (Eye+EEG+HR)"),
                 ("MM", "All + extended features")]
# extended configurations also evaluated on the validation subset and Exp 5
EXT_HOLDOUT = [("EYE", "Eye + extended features", EYE_ALL + EYE_NEW, "ridge"),
              ("EYE", "Eye", EYE_ALL, "stack"),
              ("MM", "All + extended features", EXT_SETS["MM"]["All + extended features"], "ridge"),
              ("MM", "All (Eye+EEG+HR)", EYE_ALL + EEG_ALL + HR_ALL, "stack"),
              ("MM", "EEG Riemannian tangent space", [RIEM_TS], "ridge")]


# %% Validation schemes (development learners) and locked evaluations
SCHEMES = ["naive", "T1", "T2", "T3", "T4"]
SCHEME_LABEL = {"naive": "Random rows (leaky)", "T1": "New learners", "T2": "New videos",
                "T3": "New learners + videos", "T4": "New cohort", "T5": "New condition (Exp 5)",
                "H1": "Hold-out learners", "H3": "Hold-out learners + new videos"}
N_REP = {"naive": max(1, N_REP_T1 // 2), "T1": N_REP_T1, "T2": 1, "T3": N_REP_T3, "T4": 1}
# computationally expensive learners use the first repeats only (same splits as ridge)
SLOW_MODELS = ("gp", "rank", "stack")
N_REP_SLOW = {"T1": min(N_REP_T1, 5), "T3": min(N_REP_T3, 3)}


def n_rep_for(scheme, model="ridge"):
    n = N_REP.get(scheme, 1)
    return min(n, N_REP_SLOW.get(scheme, n)) if model in SLOW_MODELS else n


def make_splits(ds, scheme, rep=0, rows_mask=None):
    """(train_idx, test_idx, available_mask) tuples restricted to development learners."""
    r = ds.rows
    dev_mask = (r["role"] == "dev").values if rows_mask is None else rows_mask
    dev = np.where(dev_mask)[0]
    seed = SEED + 101 * rep
    out = []
    if scheme == "naive":
        f = np.random.default_rng(seed).permutation(len(dev)) % 10
        out = [(dev[f != k], dev[f == k]) for k in range(10)]
    elif scheme == "T1":
        f = group_folds(r["pid"].values[dev], 5, seed)
        out = [(dev[f != k], dev[f == k]) for k in range(5)]
    elif scheme == "T2":
        v = r["video"].values[dev]
        out = [(dev[v != u], dev[v == u]) for u in np.unique(v)]
    elif scheme == "T3":
        f = group_folds(r["pid"].values[dev], 5, seed)
        v = r["video"].values[dev]
        for u in np.unique(v):
            for k in range(5):
                te, tr = dev[(v == u) & (f == k)], dev[(v != u) & (f != k)]
                if len(te):
                    out.append((tr, te))
    elif scheme == "T4":
        ex = r["exp"].values[dev]
        out = [(dev[ex != e], dev[ex == e]) for e in np.unique(ex)]
    return [(tr, te, dev_mask) for tr, te in out]


def final_splits(ds, scheme):
    """Locked evaluations: H1 hold-out learners; H3 hold-out learners on videos removed
    from training; T5 Exp 5 (changed condition).  Models are trained on development
    learners only."""
    r = ds.rows
    dev = np.where(r["role"] == "dev")[0]
    if scheme == "H1":
        return [(dev, np.where(r["role"] == "hold")[0], np.isin(r["role"], ["dev", "hold"]))]
    if scheme == "H3":
        out = []
        for v in np.unique(r["video"].values[r["role"] == "hold"]):
            te = np.where((r["role"] == "hold") & (r["video"] == v))[0]
            out.append((dev[r["video"].values[dev] != v], te, np.isin(r["role"], ["dev", "hold"])))
        return out
    if scheme == "T5":
        te = np.where(r["role"] == "ext")[0]
        return [(dev, te, np.isin(r["role"], ["dev", "ext"]))] if len(te) else []
    raise ValueError(scheme)


def cv_predict(ds, feats, scheme, model="ridge", mode="dg", windows=None, policy="cell",
               ref_size=None, rep=0, splits=None, extra=None, ref_mode="both"):
    """Out-of-fold predictions per window for one repeat.  Training targets are
    within-cell z-scores computed from training rows only.
    extra: callable(X, tr, te, avail, wi, y) -> X augmented (learner-history features)."""
    r = ds.rows
    y = r["y"].values
    windows = range(len(WINDOWS)) if windows is None else windows
    if splits is None:
        splits = make_splits(ds, scheme, rep) if scheme in SCHEMES else final_splits(ds, scheme)
    rng = np.random.default_rng(SEED + 7919 * rep)
    pid, cells, vids = r["pid"].values, r["cell"].values, r["video"].values
    preds = {wi: np.full(len(r), np.nan) for wi in windows}
    for tr, te, avail in splits:
        tm = np.zeros(len(r), bool)
        tm[te] = True
        ytr = zscore_cells(y, cells, tr)
        tr = tr[~np.isnan(ytr[tr])]
        for wi in windows:
            X = build_X(ds, wi, tm, avail, feats, mode, policy, ref_size, rng, ref_mode=ref_mode) if feats \
                else np.zeros((len(r), 0))
            if extra is not None:
                X = extra(X, tr, te, avail, wi, y)
            m = model if X.shape[1] else "null"
            if X.shape[1] == 0:
                X = np.zeros((len(r), 1))
            if m == "logit":
                yb = (pd.Series(y[tr]).groupby(cells[tr]).rank(pct=True).values <= 1 / 3).astype(int)
                preds[wi][te] = logit_fit_predict(X[tr], yb, pid[tr], X[te])
            else:
                preds[wi][te] = MODELS[m](X[tr], ytr[tr], pid[tr], X[te], ctr=cells[tr], vtr=vids[tr])
    return preds


def other_mean(V, pid, avail):
    """Mean of each learner's OTHER available rows (row itself excluded)."""
    out = np.full(V.shape, np.nan)
    for p in np.unique(pid[avail]):
        idx = np.where((pid == p) & avail)[0]
        if len(idx) < 2:
            continue
        S = np.nansum(V[idx], 0)
        N = (~np.isnan(V[idx])).sum(0)
        for i in idx:
            n = N - ~np.isnan(V[i])
            with np.errstate(invalid="ignore", divide="ignore"):
                out[i] = (S - np.nan_to_num(V[i])) / np.where(n > 0, n, np.nan)
    return out


def make_extra(ds, kind, phys_feats=None):
    """Learner-history inputs computed inside each fold:
    'hist'  mean z-score of the learner's OTHER videos (standardised with training
            statistics).  Scenario: those quizzes were already taken.  Presentation
            order is not in the dataset, so this is an optimistic upper bound.
    'prof'  mean physiology of the learner's other videos (inputs only, no labels).
    'cur'   the current-video physiology passed in X."""
    r = ds.rows
    pid, cells = r["pid"].values, r["cell"].values

    def f(X, tr, te, avail, wi, y):
        parts = []
        if "hist" in kind:
            z = zscore_cells(y, cells, tr, apply_all=True)
            parts.append(other_mean(z[:, None], pid, avail))
        if "prof" in kind:
            tm = np.zeros(len(r), bool)
            tm[te] = True
            parts.append(other_mean(build_X(ds, wi, tm, avail, phys_feats, "dg"), pid, avail))
        if "cur" in kind:
            parts.append(X)
        return np.column_stack(parts)
    return f


# %% Metrics for the within-cell estimand, bootstrap, permutation, multiplicity
def _r(a, b):
    m = ~(np.isnan(a) | np.isnan(b))
    if m.sum() < 5 or np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return np.nan
    return float(np.corrcoef(a[m], b[m])[0, 1])


def _cell_groups(rows, m):
    cells = rows["cell"].values
    return [np.where(m & (cells == c))[0] for c in np.unique(cells[m])]


def wcell_r_batch(W, X, y, groups):
    """Within-cell weighted Pearson r, Fisher-z averaged across cells (weights n_c - 3).
    W: (B, n) non-negative row weights (bootstrap multiplicities; ones = point estimate)
    X: (K, n) predictions (K CV repeats); y: (n,) raw proportion correct.
    Returns (B, K).  Invariant to any cell-specific location/scale of y or X."""
    B, K = W.shape[0], X.shape[0]
    num, den = np.zeros((B, K)), np.zeros((B, K))
    for idx in groups:
        w, x, yy = W[:, idx], X[:, idx], y[idx]
        sw = w.sum(1)
        ok = sw >= 5
        if not ok.any():
            continue
        swc = np.where(ok, sw, np.nan)[:, None]
        sx, sy = w @ x.T, (w @ yy)[:, None]
        sxx, syy, sxy = w @ (x * x).T, (w @ (yy * yy))[:, None], w @ (x * yy).T
        cov = sxy - sx * sy / swc
        vx = sxx - sx ** 2 / swc
        vy = syy - sy ** 2 / swc
        with np.errstate(invalid="ignore", divide="ignore"):
            r = cov / np.sqrt(vx * vy)
        z = np.arctanh(np.clip(r, -0.999, 0.999))
        wt = np.clip(sw - 3, 0, None)[:, None] * np.ones((1, K))
        good = np.isfinite(z) & (wt > 0)
        num += np.where(good, z * wt, 0)
        den += np.where(good, wt, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.tanh(num / den)


def _prep_eval(P, rows, mask=None, P2=None):
    """Rows usable for evaluation: outcome present, predicted in every repeat."""
    P = np.atleast_2d(P)
    m = ~np.isnan(rows["y"].values) & ~np.isnan(P).any(0)
    if P2 is not None:
        m &= ~np.isnan(np.atleast_2d(P2)).any(0)
    if mask is not None:
        m &= mask
    return m


def _boot_weights(rows, idx, n_boot, seed, two_way=False, video_only=False):
    """Learner-cluster (optionally learner x video, 'pigeonhole') bootstrap weights;
    video_only resamples videos only (uncertainty decomposition)."""
    rng = np.random.default_rng(seed)
    lu, li = np.unique(rows["pid"].values[idx], return_inverse=True)
    cl = np.stack([np.bincount(rng.integers(0, len(lu), len(lu)), minlength=len(lu))
                   for _ in range(n_boot)])
    W = cl[:, li].astype(float)
    if video_only:
        W = np.ones_like(W)
    if two_way or video_only:
        vu, vi = np.unique(rows["video"].values[idx], return_inverse=True)
        cv = np.stack([np.bincount(rng.integers(0, len(vu), len(vu)), minlength=len(vu))
                       for _ in range(n_boot)])
        W *= cv[:, vi]
    return W


def rwv(P, rows, mask=None, P2=None, n_boot=N_BOOT, seed=SEED, two_way=False, video_only=False,
        return_boot=False):
    """Within-cell r (mean over CV repeats) with a repeat-aware bootstrap CI; if P2 is
    given, also the paired difference r(P) - r(P2) on identical rows and resamples."""
    P = np.atleast_2d(P)
    m = _prep_eval(P, rows, mask, P2)
    idx = np.where(m)[0]
    out = {"n": int(m.sum()), "n_learners": int(np.unique(rows["pid"].values[idx]).size),
           "n_cells": int(np.unique(rows["cell"].values[idx]).size) if len(idx) else 0}
    if len(idx) < 10:
        return dict(out, r=np.nan, r_lo=np.nan, r_hi=np.nan, r_rep=np.array([np.nan]))
    sub = rows.iloc[idx].reset_index(drop=True)
    groups = _cell_groups(sub, np.ones(len(sub), bool))
    y = sub["y"].values
    X = P[:, idx]
    r_rep = wcell_r_batch(np.ones((1, len(idx))), X, y, groups)[0]
    out.update(r=float(np.nanmean(r_rep)), r_rep=r_rep, r_sd_repeats=float(np.nanstd(r_rep)),
               r_min_repeats=float(np.nanmin(r_rep)), r_max_repeats=float(np.nanmax(r_rep)))
    if n_boot:
        W = _boot_weights(sub, np.arange(len(sub)), n_boot, seed, two_way, video_only)
        bv = np.nanmean(wcell_r_batch(W, X, y, groups), 1)
        out.update(r_lo=float(np.nanpercentile(bv, 2.5)), r_hi=float(np.nanpercentile(bv, 97.5)),
                   r_se_boot=float(np.nanstd(bv)), z_se_boot=float(np.nanstd(np.arctanh(np.clip(bv, -.999, .999)))))
        if return_boot:
            out["boot"] = bv
        if P2 is not None:
            X2 = np.atleast_2d(P2)[:, idx]
            r2 = wcell_r_batch(np.ones((1, len(idx))), X2, y, groups)[0]
            b2 = np.nanmean(wcell_r_batch(W, X2, y, groups), 1)
            d = bv - b2
            if return_boot:
                out["boot_delta"] = d
            out.update(r2=float(np.nanmean(r2)), delta=float(np.nanmean(r_rep) - np.nanmean(r2)),
                       d_lo=float(np.nanpercentile(d, 2.5)), d_hi=float(np.nanpercentile(d, 97.5)),
                       d_lo_one_sided=float(np.nanpercentile(d, 5)),
                       p_boot_two_sided=float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))))
    return out


def auc_wcell(pred, rows, mask=None):
    """At-risk (bottom third of the evaluated cohort for that cell) AUC within cells,
    averaged with weights n_c."""
    m = ~np.isnan(pred) & ~np.isnan(rows["risk"].values.astype(float))
    if mask is not None:
        m &= mask
    a, w = [], []
    for idx in _cell_groups(rows, m):
        yb = rows["risk"].values[idx].astype(int)
        if 0 < yb.sum() < len(yb) and np.std(pred[idx]) > 0:
            a.append(roc_auc_score(yb, -pred[idx]))
            w.append(len(idx))
    return float(np.average(a, weights=w)) if w else np.nan


def describe_decomposition(p, rows, mask):
    """Descriptive: pooled r on within-(cell x role) z-scores (a pooled metric for
    development rows) and its within-/between-learner parts."""
    m = mask & ~np.isnan(p) & ~np.isnan(rows["yz"].values)
    d = pd.DataFrame({"p": p[m], "y": rows["yz"].values[m], "pid": rows["pid"].values[m]})
    out = {"r_pooled_v2metric": _r(d["p"].values, d["y"].values)}
    dw = d[d.groupby("pid")["y"].transform("size") >= 2]
    out["r_within_learner"] = _r((dw["p"] - dw.groupby("pid")["p"].transform("mean")).values,
                                 (dw["y"] - dw.groupby("pid")["y"].transform("mean")).values)
    gm = d.groupby("pid")[["p", "y"]].mean()
    out["r_between_learner"] = _r(gm["p"].values, gm["y"].values)
    return out


def summarize(P, rows, mask=None, n_boot=N_BOOT, two_way=False):
    """P: (K, n) predictions for one window.  Within-cell r (primary), AUC (within cell),
    and descriptive decomposition (averaged over repeats).  two_way adds the learner x
    video bootstrap interval (r_lo2, r_hi2), the primary interval for held-out videos."""
    P = np.atleast_2d(P)
    m = _prep_eval(P, rows, mask)
    o = rwv(P, rows, m, n_boot=n_boot)
    o.pop("r_rep", None)
    if two_way and n_boot:
        o2 = rwv(P, rows, m, n_boot=N_BOOT2, two_way=True, seed=SEED + 11)
        o["r_lo2"], o["r_hi2"] = o2.get("r_lo", np.nan), o2.get("r_hi", np.nan)
    o["AUC"] = float(np.nanmean([auc_wcell(p, rows, m) for p in P]))
    ds = [describe_decomposition(p, rows, m) for p in P]
    for k in ds[0]:
        o[k] = float(np.nanmean([x[k] for x in ds]))
    return o


def permute_y(rows, rng, mask):
    """Shuffle complete label vectors between learners within experiment (rows in mask).
    Exchangeability holds under H0 (features independent of outcomes) for learners of
    the same experiment; within-learner dependence of outcomes is preserved."""
    y = rows["y"].values.copy().astype(float)
    lab = rows.set_index(["pid", "stim"])["y"]
    for e, g in rows[mask].groupby("exp"):
        p = g["pid"].unique()
        mp = dict(zip(p, rng.permutation(p)))
        y[g.index.values] = lab.reindex(list(zip(g["pid"].map(mp), g["stim"]))).values
    return y


def _cv_stat(rows, Xc, splits_by_rep, wi, y, groups, eval_idx):
    preds = np.full((len(splits_by_rep), len(rows)), np.nan)
    for rep, splits in enumerate(splits_by_rep):
        for fi, (tr, te, av) in enumerate(splits):
            yt = zscore_cells(y, rows["cell"].values, tr)
            tr2 = tr[~np.isnan(yt[tr])]
            X = Xc[(rep, fi, wi)]
            preds[rep, te] = ridge_fit_predict(X[tr2], yt[tr2], rows["pid"].values[tr2], X[te])
    Xe = preds[:, eval_idx]
    ye = y[eval_idx]
    ok = ~np.isnan(ye)                     # permuted vectors can leave rows without outcome
    g_ok = [g[ok[g]] for g in groups]
    return float(np.nanmean(wcell_r_batch(np.ones((1, len(eval_idx))), Xe, np.where(ok, ye, 0.0), g_ok)))


def perm_worker(rows, Xc, splits_by_rep, wins, seeds, eval_idx, groups):
    dev = (rows["role"] == "dev").values
    out = []
    for sd in seeds:
        yp = permute_y(rows, np.random.default_rng(sd), dev)
        out.append([_cv_stat(rows, Xc, splits_by_rep, wi, yp, groups, eval_idx) for wi in wins])
    return out


def permutation_test(ds, feats, scheme, wins, n_perm=N_PERM, n_rep=None):
    """Learner-level permutation test of the REPORTED statistic (within-cell r averaged
    over all CV repeats of the scheme).  Features do not depend on labels and are built
    once per fold."""
    r = ds.rows
    n_rep = N_REP[scheme] if n_rep is None else n_rep
    splits_by_rep = [make_splits(ds, scheme, rep) for rep in range(n_rep)]
    Xc = {}
    for rep, splits in enumerate(splits_by_rep):
        rng = np.random.default_rng(SEED + 7919 * rep)
        for fi, (tr, te, av) in enumerate(splits):
            tm = np.zeros(len(r), bool)
            tm[te] = True
            for wi in wins:
                Xc[(rep, fi, wi)] = build_X(ds, wi, tm, av, feats, "dg", "cell", None, rng)
    eval_idx = np.where((r["role"] == "dev").values & ~np.isnan(r["y"].values))[0]
    sub = r.iloc[eval_idx].reset_index(drop=True)
    groups = _cell_groups(sub, np.ones(len(sub), bool))
    obs = np.array([_cv_stat(r, Xc, splits_by_rep, wi, r["y"].values, groups, eval_idx) for wi in wins])
    chunks = np.array_split(SEED + 5000 + np.arange(n_perm), N_JOBS)
    null = Parallel(n_jobs=N_JOBS)(delayed(perm_worker)(r, Xc, splits_by_rep, wins, c, eval_idx, groups)
                                   for c in chunks)
    null = np.array([v for ch in null for v in ch])
    p = np.array([(1 + np.sum(null[:, j] >= obs[j])) / (n_perm + 1) for j in range(len(wins))])
    return obs, p, null


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def test_label_permutation(p, rows, mask, n_perm, seed):
    """Fixed model: permute outcome vectors between test learners within experiment;
    statistic = within-cell r."""
    rng = np.random.default_rng(seed)
    idx = np.where(mask & ~np.isnan(p) & ~np.isnan(rows["y"].values))[0]
    sub = rows.iloc[idx].reset_index(drop=True)
    groups = _cell_groups(sub, np.ones(len(sub), bool))
    pt = p[idx][None]
    obs = wcell_r_batch(np.ones((1, len(idx))), pt, sub["y"].values, groups)[0, 0]
    lab = sub.set_index(["pid", "stim"])["y"]
    null = np.empty(n_perm)
    for b in range(n_perm):
        yp = np.full(len(sub), np.nan)
        for e, g in sub.groupby("exp"):
            pids = g["pid"].unique()
            mp = dict(zip(pids, rng.permutation(pids)))
            yp[g.index.values] = lab.reindex(list(zip(g["pid"].map(mp), g["stim"]))).values
        ok = ~np.isnan(yp)
        gr = _cell_groups(sub, ok)
        null[b] = wcell_r_batch(np.ones((1, len(idx))), pt, np.where(ok, yp, 0), gr)[0, 0]
    return float((1 + np.sum(null >= obs)) / (n_perm + 1))


# %% Temporal CNN on 5-s bin sequences (deep-learning comparison)
CNN_EYE_RAW = ["blink_n", "fix_n", "sacc_n", "gaze_sd", "track_loss", "pupil_mean", "pupil_sd"]
CNN_EYE_PAIR = {"isc_gaze": ["gx", "gy"], "isc_pupil": ["pu"], "gaze_dist": ["gd"]}
CNN_EEG_PAIR = {"isc_eeg1": ["e1"], "isc_eeg2": ["e2"], "isc_eeg3": ["e3"]}


def build_seq(ds, test_mask, avail, use_eeg):
    r = ds.rows
    seqs = [None] * len(r)
    vidx = r["vidx"].values
    for c in np.unique(r["cell"].values[avail]):
        g = np.where((r["cell"].values == c) & avail)[0]
        R = reference_rows(ds, g, test_mask, avail)
        u = np.union1d(g, R)
        d = ds.videos[r["video"].values[g[0]]]
        raw = np.stack([d["raw"][(r["exp"].iat[i], r["sub"].iat[i])] for i in u]).astype(float)
        chans = [raw[:, :, RI[k]] for k in CNN_EYE_RAW]
        pairs = dict(CNN_EYE_PAIR)
        if use_eeg:
            for rg in REGIONS:
                tot = raw[:, :, RI[f"pow_total_{rg}"]]
                chans += [np.log10(raw[:, :, RI[f"pow_{b}_{rg}"]] / tot)
                          for b in ["delta", "theta", "alpha", "beta"]]
            pairs.update(CNN_EEG_PAIR)
        for sigs in pairs.values():
            M = np.mean([d["pairs"][SIG_IDX[s]] for s in sigs], 0).astype(float)
            M = M[:, vidx[u]][:, :, vidx[R]]
            M[:, u[:, None] == R[None, :]] = np.nan
            chans.append(np.nanmean(M, axis=2).T)
        A = np.stack(chans, -1)
        inR = np.isin(u, R)
        mu, sd = np.nanmean(A[inR], 0), np.nanstd(A[inR], 0)
        A = np.clip(np.nan_to_num((A - mu) / np.where(sd > 1e-12, sd, np.nan)), -5, 5)
        gset = set(g.tolist())
        for j, gi in enumerate(u):
            if gi in gset:
                seqs[gi] = A[j].astype(np.float32)
    return seqs


def cnn_fold(seqs, ytr, tr, te, ks_te, n_seeds=3, epochs=150):
    import torch
    import torch.nn as nn
    torch.set_num_threads(1)
    C = seqs[tr[0]].shape[1]
    Tmax = max(s.shape[0] for s in seqs if s is not None)

    def batch(idx, ks):
        x = np.zeros((len(idx), C, Tmax), np.float32)
        m = np.zeros((len(idx), Tmax), np.float32)
        for j, (i, k) in enumerate(zip(idx, ks)):
            x[j, :, :k] = seqs[i][:k].T
            m[j, :k] = 1
        return torch.from_numpy(x), torch.from_numpy(m)

    class Net(nn.Module):
        def __init__(self, c, h=12):
            super().__init__()
            self.c1 = nn.Conv1d(c, h, 3, padding=1)
            self.c2 = nn.Conv1d(h, h, 3, padding=2, dilation=2)
            self.do = nn.Dropout(0.3)
            self.out = nn.Linear(h, 1)

        def forward(self, x, m):
            h = torch.relu(self.c1(self.do(x))) * m[:, None]
            h = torch.relu(self.c2(h)) * m[:, None]
            return self.out(self.do(h.sum(-1) / m.sum(-1, keepdim=True)))[:, 0]

    nbs = np.array([seqs[i].shape[0] for i in tr])
    yt = torch.tensor(ytr, dtype=torch.float32)
    preds = np.zeros((len(WINDOWS), len(te)))
    for s in range(n_seeds):
        torch.manual_seed(SEED + s)
        rng = np.random.default_rng(SEED + s)
        net = Net(C)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=5e-2)
        for _ in range(epochs):
            net.train()
            ks = np.maximum(1, np.round(rng.uniform(0.05, 1.0, len(tr)) * nbs).astype(int))
            x, m = batch(tr, ks)
            loss = ((net(x, m) - yt) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            for wi in range(len(WINDOWS)):
                x, m = batch(te, ks_te[wi])
                preds[wi] += net(x, m).numpy() / n_seeds
    return preds


def cnn_cv(ds, scheme, use_eeg, rep):
    r = ds.rows
    jobs = []
    for tr, te, avail in make_splits(ds, scheme, rep):
        tm = np.zeros(len(r), bool)
        tm[te] = True
        ytr = zscore_cells(r["y"].values, r["cell"].values, tr)
        tr = tr[~np.isnan(ytr[tr])]
        seqs = build_seq(ds, tm, avail, use_eeg)
        ks_te = [[ds.videos[r["video"].iat[i]]["k"][wi] for i in te] for wi in range(len(WINDOWS))]
        jobs.append((seqs, ytr[tr], tr, te, ks_te))
    res = Parallel(n_jobs=N_JOBS)(delayed(cnn_fold)(*j) for j in jobs)
    P = np.full((len(WINDOWS), len(r)), np.nan)
    for (s, y, tr, te, k), p in zip(jobs, res):
        P[:, te] = p
    return P


# %% ROCKET random-convolution features on bin sequences
N_ROCKET = 100 if QUICK else 500


def rocket_kernels(C, n=N_ROCKET, seed=SEED):
    """Multivariate ROCKET kernels (Dempster et al., 2020): random length, weights, bias,
    dilation and channel subset; features are PPV and max of each convolution."""
    rng = np.random.default_rng(seed)
    ks = []
    for _ in range(n):
        L = int(rng.choice([7, 9, 11]))
        nc = int(rng.integers(1, min(C, 3) + 1))
        ch = rng.choice(C, nc, replace=False)
        w = rng.normal(0, 1, (nc, L))
        w -= w.mean(1, keepdims=True)
        ks.append({"L": L, "ch": ch, "w": w, "b": rng.uniform(-1, 1),
                   "d": int(2 ** rng.uniform(0, np.log2(64 / (L - 1))))})
    return ks


def rocket_transform(A, ks):
    """A: (n, C, T) sequences of equal length -> (n, 2 * len(ks)) features."""
    n, C, T = A.shape
    out = np.zeros((n, 2 * len(ks)), np.float32)
    for j, k in enumerate(ks):
        pad = (k["L"] - 1) * k["d"] // 2
        Ap = np.pad(A[:, k["ch"]], ((0, 0), (0, 0), (pad, pad)))
        z = np.full((n, T), k["b"])
        for l in range(k["L"]):
            o = l * k["d"]
            seg = Ap[:, :, o:o + T]
            if seg.shape[2] < T:
                seg = np.pad(seg, ((0, 0), (0, 0), (0, T - seg.shape[2])))
            z += np.einsum("nct,c->nt", seg, k["w"][:, l])
        out[:, 2 * j] = (z > 0).mean(1)
        out[:, 2 * j + 1] = z.max(1)
    return out


def rocket_fold(seqs, rows_video, ks_by_row, ytr, tr, te, gtr, ker):
    """ROCKET features for training and test rows, truncated to each window, then ridge."""
    warnings.filterwarnings("ignore")
    preds = np.zeros((len(WINDOWS), len(te)))
    idx = np.concatenate([tr, te])
    for wi in range(len(WINDOWS)):
        Fz = {}
        for v in np.unique(rows_video[idx]):
            m = idx[rows_video[idx] == v]
            k = ks_by_row[m[0]][wi]
            A = np.stack([seqs[i][:k].T for i in m])
            for i, f in zip(m, rocket_transform(A, ker)):
                Fz[i] = f
        preds[wi] = ridge_fit_predict(np.stack([Fz[i] for i in tr]), ytr, gtr, np.stack([Fz[i] for i in te]))
    return preds


def rocket_cv(ds, scheme, use_eeg, rep):
    r = ds.rows
    jobs = []
    for tr, te, avail in make_splits(ds, scheme, rep):
        tm = np.zeros(len(r), bool)
        tm[te] = True
        ytr = zscore_cells(r["y"].values, r["cell"].values, tr)
        tr = tr[~np.isnan(ytr[tr])]
        jobs.append((build_seq(ds, tm, avail, use_eeg), ytr[tr], tr, te))
    C = next(s for s in jobs[0][0] if s is not None).shape[1]
    ker = rocket_kernels(C)
    ks_by_row = {i: ds.videos[r["video"].iat[i]]["k"] for i in range(len(r))}
    res = Parallel(n_jobs=N_JOBS)(delayed(rocket_fold)(s, r["video"].values, ks_by_row, y, tr, te,
                                                       r["pid"].values[tr], ker) for s, y, tr, te in jobs)
    P = np.full((len(WINDOWS), len(r)), np.nan)
    for (s, y, tr, te), p in zip(jobs, res):
        P[:, te] = p
    return P


# %% Analysis runners
def run_config(ds, feats, scheme, model="ridge", mode="dg", policy="cell", ref_size=None,
               n_rep=None, extra=None, rows_mask=None, reps=None, ref_mode="both"):
    """Repeated CV -> array (R, n_windows, n_rows) of out-of-fold predictions.
    rows_mask restricts training, reference viewers and evaluation (sensitivity analyses).
    reps: subset of repeat indices (repeats are run as separate parallel jobs)."""
    warnings.filterwarnings("ignore")            # worker processes do not inherit filters
    n_rep = N_REP.get(scheme, 1) if n_rep is None else n_rep
    reps = list(range(n_rep)) if reps is None else list(reps)
    P = np.full((len(reps), len(WINDOWS), len(ds.rows)), np.nan)
    for j, rep in enumerate(reps):
        sp = make_splits(ds, scheme, rep, rows_mask) if rows_mask is not None else None
        pr = cv_predict(ds, feats, scheme, model, mode, None, policy, ref_size, rep=rep, extra=extra,
                        splits=sp, ref_mode=ref_mode)
        for wi in range(len(WINDOWS)):
            P[j, wi] = pr[wi]
    return P


def mixed_within_between(df, xcol, ycol="yz"):
    """yz ~ within + between + (1 | learner); predictors standardised (z)."""
    d = df[["pid", xcol, ycol]].dropna().copy()
    d = d[d.groupby("pid")[xcol].transform("size") >= 2]
    if d["pid"].nunique() < 10:
        return {}
    d["between"] = d.groupby("pid")[xcol].transform("mean")
    d["within"] = d[xcol] - d["between"]
    for c in ("between", "within"):
        d[c] = (d[c] - d[c].mean()) / (d[c].std() + 1e-12)
    m = None
    for meth in ("bfgs", "powell"):       # L-BFGS can stop at a degenerate boundary fit
        try:
            fit = smf.mixedlm(f"{ycol} ~ within + between", d, groups=d["pid"]).fit(reml=True, method=meth)
        except Exception:
            continue
        if (fit.converged and np.all(np.isfinite(fit.bse[["within", "between"]]))
                and fit.bse[["within", "between"]].max() < 10):
            m = fit
            break
    if m is None:
        return {}
    ci = m.conf_int()
    ols = smf.ols(f"{ycol} ~ within + between", d).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d["pid"])[0]})
    return {"n": len(d), "n_learners": d["pid"].nunique(),
            "group_var": float(m.cov_re.iloc[0, 0]),
            "ols_cluster_b_within": ols.params["within"], "ols_cluster_p_within": ols.pvalues["within"],
            "ols_cluster_b_between": ols.params["between"], "ols_cluster_p_between": ols.pvalues["between"],
            "b_within": m.params["within"], "b_within_lo": ci.loc["within", 0],
            "b_within_hi": ci.loc["within", 1], "p_within": m.pvalues["within"],
            "b_between": m.params["between"], "b_between_lo": ci.loc["between", 0],
            "b_between_hi": ci.loc["between", 1], "p_between": m.pvalues["between"]}


def mixed_raw_cellfe(df, xcol):
    """Standardisation-free check: raw proportion correct ~ within + between +
    experiment x video fixed effects + (1 | learner)."""
    d = df[["pid", "cell", "y", xcol]].dropna().copy()
    d = d[d.groupby("pid")[xcol].transform("size") >= 2]
    if d["pid"].nunique() < 10:
        return {}
    d["between"] = d.groupby("pid")[xcol].transform("mean")
    d["within"] = d[xcol] - d["between"]
    for c in ("between", "within"):
        d[c] = (d[c] - d[c].mean()) / (d[c].std() + 1e-12)
    for meth in ("bfgs", "powell"):
        try:
            m = smf.mixedlm("y ~ within + between + C(cell)", d, groups=d["pid"]).fit(reml=True, method=meth)
        except Exception:
            continue
        if m.converged and np.all(np.isfinite(m.bse[["within", "between"]])):
            ci = m.conf_int()
            return {"n": len(d), "n_learners": d["pid"].nunique(),
                    "b_within_raw": m.params["within"], "b_within_raw_lo": ci.loc["within", 0],
                    "b_within_raw_hi": ci.loc["within", 1], "p_within_raw": m.pvalues["within"],
                    "b_between_raw": m.params["between"], "b_between_raw_lo": ci.loc["between", 0],
                    "b_between_raw_hi": ci.loc["between", 1], "p_between_raw": m.pvalues["between"]}
    return {}


def abs_analysis(ds, P, scheme):
    """Absolute proportion correct.  Baselines: training mean of the experimental
    condition, and of the experiment x video cell (only defined if the video was seen
    in training).  Physiology adds the relative prediction scaled by the training SD."""
    r = ds.rows
    y = r["y"].values
    out = {k: [] for k in ("R2_condition_mean", "R2_video_x_condition_mean",
                           "R2_condition_plus_physiology", "R2_cell_plus_physiology")}
    for rep in range(P.shape[0]):
        b_exp, b_cell = np.full(len(y), np.nan), np.full(len(y), np.nan)
        s_exp, s_cell = np.full(len(y), np.nan), np.full(len(y), np.nan)
        for tr, te, av in make_splits(ds, scheme, rep):
            for c in np.unique(r["cell"].values[te]):
                ti = te[r["cell"].values[te] == c]
                e = r["exp"].values[ti[0]]
                trc = tr[r["cell"].values[tr] == c]
                tre = tr[r["exp"].values[tr] == e]
                b_exp[ti], s_exp[ti] = y[tre].mean(), y[tre].std(ddof=1)
                if len(trc) >= 3:
                    b_cell[ti], s_cell[ti] = y[trc].mean(), y[trc].std(ddof=1)
        rel = P[rep]
        for nm, pred in (("R2_condition_mean", b_exp), ("R2_video_x_condition_mean", b_cell),
                         ("R2_condition_plus_physiology", b_exp + s_exp * rel),
                         ("R2_cell_plus_physiology", b_cell + s_cell * rel)):
            m = ~np.isnan(pred) & ~np.isnan(y)
            out[nm].append(1 - np.sum((y[m] - pred[m]) ** 2) / np.sum((y[m] - y[m].mean()) ** 2)
                           if m.sum() > 10 else np.nan)
    return {k: float(np.nanmean(v)) for k, v in out.items()}


# %% Evaluation masks, sealed Exp 2 predictions, scoring audit
def eval_mask(ds, fname, track_loss=None):
    """Rows on which a configuration is trained AND evaluated (development learners,
    optionally restricted for sensitivity analyses)."""
    r = ds.rows
    m = (r["role"] == "dev").values
    if "[excl. Exp 1]" in fname:
        m &= r["exp"].values != 1
    if "[excl. track loss > 50%]" in fname:
        m &= track_loss <= 0.5
    if fname.startswith("E1:"):
        m &= r["exp"].values == 1
    if "[excl. Enzyme]" in fname:
        m &= r["video"].values != "Enzyme"
    return m


def scoring_audit():
    """Exp 1 / Exp 2: answer keys, missing values, duplicates, scoring-rule consistency."""
    rows = []
    for e in (1, 2):
        q = load_items(e)
        s = pd.read_csv(dpath(e, "phenotype", "stimuli_questionnaire_scores.tsv"), sep="\t", na_values=["n/a"])
        s = s.rename(columns={"stim_no": "stim", "stimulus_id": "stim"})
        rec = q.groupby(["participant_id", "stim", "question_type"])["val"].agg(["sum", "count"]).unstack()
        rec.columns = [f"{a}_{b}" for a, b in rec.columns]
        j = rec.reset_index().merge(s, on=["participant_id", "stim"])
        mshare = q[q["question_type"] == "memory"].groupby("participant_id")["answer"].agg(
            lambda a: a.value_counts(normalize=True).iloc[0])
        rows.append({"exp": e, "item_rows": len(q), "participants_item_file": q["participant_id"].nunique(),
                     "participants_score_file": s["participant_id"].nunique(),
                     "missing_values_item_file": int(q[["answer", "correct_answer", "is_correct"]].isna().sum().sum()),
                     "answer_codes": ",".join(map(str, sorted(q["answer"].unique()))),
                     "answer_key_values": ",".join(map(str, sorted(q["correct_answer"].unique()))),
                     "is_correct_equals_answer_eq_key": bool(((q["answer"] == q["correct_answer"]).astype(int)
                                                              == q["is_correct"]).all()),
                     "duplicate_item_rows": int(q.duplicated(["participant_id", "stim", "question_type", "item"]).sum()),
                     "memory_score_equals_item_sum": bool((j["sum_memory"] == j["memory_score"]).all()),
                     "domain_score_equals_item_sum": bool((j["sum_domain"] == j["domain_score"]).all()),
                     "n_items_equals_file_total": bool((j["count_memory"] == j["total_memory_questions"]).all()),
                     "median_modal_option_share_per_participant": float(mshare.median()),
                     "max_modal_option_share_per_participant": float(mshare.max())})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(TAB, "audit_scoring_consistency.csv"), index=False)
    return out


def sealed_exp2_predictions(W, traits, holdout, D):
    """Label-blind predictions for Exp 2 (released labels invalid).  The final eye model is
    trained on all labelled Exp 1/3/4 learners; Exp 2 features use only Exp 2 viewers as
    unlabelled references.  Exp 2 outcomes are never read (y set to NaN in Dataset).  The
    file and its SHA-256 allow a genuinely blind future evaluation if corrected labels
    become available.  The predictions were registered with BBBD version 1.1, so they are
    recomputed from the version 1.1 inputs (Exp 2 learner list; Exp 1/3/4 training scores,
    which version 1.2 changed in one cell only) to verify the registered hash."""
    import hashlib
    sc2 = load_scores(2, v11=True)[["exp", "sub", "stim"]].assign(y=np.nan)
    vdata2 = run_extraction(W, sc2, exps=[2], tag="exp2")
    ds2 = Dataset("E2", vdata2, sc2, traits, holdout, ("eye",)).light()
    ds = D["EYE"]
    r = ds.rows
    y11 = pd.concat([load_scores(e, v11=True) for e in (1, 3, 4)]).set_index(["exp", "sub", "stim"])["y"]
    y_reg = y11.reindex(pd.MultiIndex.from_frame(r[["exp", "sub", "stim"]])).values
    trm = r["role"].isin(["dev", "hold"]).values
    n2 = len(ds2.rows)
    out = []
    for wi in range(len(WINDOWS)):
        Xtr = build_X(ds, wi, np.zeros(len(r), bool), trm, EYE_ALL, "dg")
        ytr = zscore_cells(y_reg, r["cell"].values, np.where(trm)[0])
        ok = trm & ~np.isnan(ytr)
        Xs = build_X(ds2, wi, np.ones(n2, bool), np.ones(n2, bool), EYE_ALL, "dg")
        pred = ridge_fit_predict(Xtr[ok], ytr[ok], r["pid"].values[ok], Xs)
        out.append(pd.DataFrame({"pid": ds2.rows["pid"], "video": ds2.rows["video"],
                                 "window": WINDOWS[wi], "predicted_relative_score": pred}))
    out = pd.concat(out, ignore_index=True)
    # the registered sealed file is never overwritten; the code recomputes the
    # predictions and checks that they reproduce the registered SHA-256 byte for byte.
    reg = os.path.join(OUT, "sealed_predictions_exp2_eye_model.csv")
    p = os.path.join(OUT, "sealed_predictions_exp2_eye_model_recomputed.csv")
    out.to_csv(p, index=False, float_format="%.6f")
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    h_reg = open(reg + ".sha256").read().split()[0] if os.path.exists(reg + ".sha256") else None
    if h_reg is None:
        import shutil
        shutil.copy(p, reg)
        with open(reg + ".sha256", "w") as fh:
            fh.write(h + "  sealed_predictions_exp2_eye_model.csv\n")
        h_reg = h
    return {"n_learners": int(ds2.rows["pid"].nunique()), "n_recordings": int(n2), "sha256": h_reg,
            "sha256_recomputed": h, "reproduces_registered_hash": bool(h == h_reg)}


def evaluate_sealed_exp2():
    """Evaluate the registered Exp 2 predictions against the corrected Exp 2 labels of BBBD
    version 1.2 with the protocol fixed in advance (evaluate_sealed_exp2.py: integrity check,
    label gate, S1/S2 permutation tests with Holm correction, bootstrap intervals)."""
    import subprocess
    labels = dpath(2, "phenotype", "stimuli_questionnaire_scores.tsv")
    r_ = subprocess.run([sys.executable, os.path.join(HERE, "evaluate_sealed_exp2.py"), labels],
                        capture_output=True, text=True)
    jp = os.path.join(OUT, "sealed_exp2_evaluation.json")
    if r_.returncode != 0 or not os.path.exists(jp):
        log("sealed Exp 2 evaluation did not complete:", r_.stdout[-500:], r_.stderr[-500:])
        return None
    ev = json.load(open(jp))
    rows = []
    for w in WINDOWS:
        x = ev["results"][w]
        hyp = {"100%": "S1", "15s": "S2"}.get(w)
        rows.append({"window": w, "hypothesis": {"S1": "SH1", "S2": "SH2"}.get(hyp, "secondary"), "n_learners": x["n_learners"],
                     "n_recordings": x["n_recordings"], "r": x["r"],
                     "r_lo": x["learner_ci"][0], "r_hi": x["learner_ci"][1],
                     "r_lo2": x["learner_x_video_ci"][0], "r_hi2": x["learner_x_video_ci"][1],
                     "p_one_sided": x["p_one_sided"],          # 10,000 permutations (protocol)
                     "p_holm": ev["primary"][hyp]["p_holm"] if hyp else np.nan, "at_risk_auc": x["at_risk_auc"]})
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "sealed_exp2_evaluation.csv"), index=False)
    log("sealed Exp 2 evaluation", {k: ev[k] for k in ("label_gate", "primary") if k in ev})
    return ev


# %% Extended analyses (all exploratory)
def spearman_brown_unequal(r, k1, k2):
    """Reliability of a whole window from the correlation r of two parts of k1 and k2 bins,
    assuming parallel 5-s bins (unit reliability rho; part reliability k rho / (1 + (k-1) rho),
    correlation between parts sqrt(rel1 rel2)).  Reduces to 2r / (1 + r) for equal halves."""
    from scipy.optimize import brentq
    if r is None or not np.isfinite(r):
        return np.nan
    if k1 == k2:
        return 2 * r / (1 + r)
    if r <= 0:
        return r
    rel = lambda rho, k: k * rho / (1 + (k - 1) * rho)
    rho = brentq(lambda x: np.sqrt(rel(x, k1) * rel(x, k2)) - r, 1e-9, 1 - 1e-9) if r < 1 else 1.0
    return float(rel(rho, k1 + k2))


def half_lengths(ds, wi):
    """Median numbers of 5-s bins in the first and second half of window wi across videos."""
    ks = np.array([d["k"][wi] for d in ds.videos.values()])
    k1 = np.maximum(1, ks // 2)
    return float(np.median(k1)), float(np.median(ks - k1))


def reml_meta(z, v):
    """Random-effects meta-analysis on Fisher z: REML tau^2, Hartung-Knapp-Sidik-Jonkman
    CI for the mean, and a 95 % prediction interval for the effect in a new video."""
    from scipy.optimize import minimize_scalar
    z, v = np.asarray(z, float), np.asarray(v, float)
    k = len(z)

    def nll(t):
        w = 1 / (v + t)
        mu = np.sum(w * z) / np.sum(w)
        return 0.5 * (np.sum(np.log(v + t)) + np.log(np.sum(w)) + np.sum(w * (z - mu) ** 2))
    t2 = float(minimize_scalar(nll, bounds=(0, 4), method="bounded").x) if k > 2 else 0.0
    t2 = 0.0 if nll(0.0) <= nll(t2) else t2
    w = 1 / (v + t2)
    mu = np.sum(w * z) / np.sum(w)
    q = np.sum(w * (z - mu) ** 2) / (k - 1)
    se = np.sqrt(max(q, 1e-12) / np.sum(w))
    tc = stats.t.ppf(0.975, k - 1)
    tp = stats.t.ppf(0.975, max(k - 2, 1))
    pi = tp * np.sqrt(t2 + se ** 2)
    vtyp = (k - 1) * np.sum(1 / v) / (np.sum(1 / v) ** 2 - np.sum(1 / v ** 2))

    # Q-profile 95 % CI for tau^2 (Viechtbauer, 2007): generalized Q(tau^2) equals the
    # chi^2_{k-1} quantiles; a bound is 0 when Q(0) is already below the quantile
    def qgen(t):
        w_ = 1 / (v + t)
        m_ = np.sum(w_ * z) / np.sum(w_)
        return float(np.sum(w_ * (z - m_) ** 2))
    from scipy.optimize import brentq

    def qroot(target):
        if qgen(0.0) <= target:
            return 0.0
        hi_ = 1.0
        while qgen(hi_) > target and hi_ < 1e3:
            hi_ *= 4
        return float(brentq(lambda t: qgen(t) - target, 0.0, hi_))
    t2_lo, t2_hi = qroot(stats.chi2.ppf(0.975, k - 1)), qroot(stats.chi2.ppf(0.025, k - 1))
    return {"k_videos": k, "r_re": np.tanh(mu), "r_re_lo": np.tanh(mu - tc * se), "r_re_hi": np.tanh(mu + tc * se),
            "pi_lo": np.tanh(mu - pi), "pi_hi": np.tanh(mu + pi), "tau": np.sqrt(t2),
            "tau_lo": np.sqrt(t2_lo), "tau_hi": np.sqrt(t2_hi), "Q": qgen(0.0),
            "I2": t2 / (t2 + vtyp), "p_re_one_sided": float(stats.t.sf(mu / se, k - 1))}


def per_video(P, rows, mask, n_boot=500, seed=SEED):
    out = []
    for v in np.unique(rows["video"].values[mask]):
        o = rwv(P, rows, mask & (rows["video"].values == v), n_boot=n_boot, seed=seed)
        if np.isfinite(o.get("r", np.nan)):
            out.append({"video": v, "n": o["n"], "n_learners": o["n_learners"], "r": o["r"],
                        "r_lo": o["r_lo"], "r_hi": o["r_hi"], "z": np.arctanh(o["r"]), "z_se": o["z_se_boot"]})
    return pd.DataFrame(out)


def sign_flip_p(z):
    """Exact one-sided sign-flip test of mean(z) > 0 with videos as the unit."""
    z = np.asarray(z, float)
    k = len(z)
    S = np.array([[1 if (b >> i) & 1 else -1 for i in range(k)] for b in range(2 ** k)])
    null = (S * z).mean(1)
    return float(np.mean(null >= z.mean() - 1e-12))


def reference_dose_response(m, r, r0, r_all):
    """Model-free reference-viewer dose-response: the number of reference viewers at which
    the reference-based model breaks even with reference-free features, and at which it
    reaches 50/80/90 % of the gain obtained with all available references (linear
    interpolation on log m between tested sizes)."""
    m, r = np.asarray(m, float), np.asarray(r, float)
    o = np.argsort(m)
    m, r = m[o], r[o]

    def first_cross(target):
        hit = np.where(r >= target)[0]
        if not len(hit):
            return np.nan
        j = hit[0]
        if j == 0:
            return float(m[0])
        x0, x1 = np.log(m[j - 1]), np.log(m[j])
        return float(np.exp(x0 + (target - r[j - 1]) * (x1 - x0) / (r[j] - r[j - 1])))
    out = {"gain_all_vs_reference_free": r_all - r0, "m_break_even": first_cross(r0)}
    for q in (0.5, 0.8, 0.9):
        out[f"m_{int(q * 100)}pct_gain"] = first_cross(r0 + q * (r_all - r0)) if r_all > r0 else np.nan
    return out


def _sal_record(e, ses, sub, st, nb, S):
    """Per-bin synchrony of one recording with the saliency model's predicted gaze trace S
    (32 Hz, video pixels): Pearson r of the gaze trace (visual angle, 32 Hz, as for gaze ISC)
    with S, separately for x and y, averaged.  Returns (bins, 32-Hz gaze trace) or None."""
    path = deriv_path(e, ses, sub, st, "eyetrack", "gaze_visualangle_eyetrack")
    if not os.path.exists(path):
        return None
    L = nb * SPB
    gz = read_cont(path)[:L, 2:4]
    if len(gz) < L:
        gz = np.vstack([gz, np.full((L - len(gz), 2), np.nan)])
    g = gz.reshape(-1, EYE_DS, 2).mean(1)
    spb = SPB // EYE_DS
    out = np.full(nb, np.nan)
    for b in range(nb):
        rs = []
        for a in (0, 1):
            x, y = g[b * spb:(b + 1) * spb, a], S[b * spb:(b + 1) * spb, a]
            ok = ~np.isnan(x) & ~np.isnan(y)
            if ok.sum() >= spb // 2 and x[ok].std() > 1e-9 and y[ok].std() > 1e-9:
                rs.append(np.corrcoef(x[ok], y[ok])[0, 1])
        if len(rs) == 2:
            out[b] = np.mean(rs)
    return out, g.astype(np.float32)


def saliency_synchrony(D):
    """Exploratory (A22): a saliency model as a synthetic reference viewer.  DeepGaze IIE
    densities (saliency_reference.py; YouTube versions of the stimuli) give a predicted gaze
    trace per video; a learner's 'saliency synchrony' is the gaze-ISC computation with this
    single synthetic viewer (window mean of the per-bin correlations).  Attaches ds.SAL
    (windows x rows) to D['EYE'] and D['MM'] and writes three descriptive tables: validity
    (attentive vs distracted viewing, Exp 1 and 3), temporal alignment of the YouTube videos
    with the recordings (lag of the maximum correlation between the predicted trace and the
    mean gaze of all viewers), and agreement with gaze ISC.  Nothing here uses outcomes."""
    import sys
    sys.path.insert(0, HERE)
    import saliency_reference as SR
    vids = D["EYE"].videos
    if not all(os.path.exists(os.path.join(CACHE_SAL, f"saliency_{v}{x}.npz")) for v in vids for x in ("", "_early")):
        log("saliency traces not found; saliency analysis skipped")
        return None
    p = os.path.join(CACHE_SAL, "saliency_sync.pkl")
    if os.path.exists(p) and not FORCE:
        with open(p, "rb") as fh:
            B = pickle.load(fh)
    else:
        log("Saliency synchrony (DeepGaze IIE as a synthetic reference viewer)")
        T = {v: SR.trace_32hz(v, vids[v]["nb"] * SPB // EYE_DS) for v in vids}
        keys = set()
        for dn in ("EYE", "MM"):
            r = D[dn].rows
            keys |= {(int(e), QUIZ_SESSION[int(e)], s_, int(st), v) for e, s_, st, v in
                     r[["exp", "sub", "stim", "video"]].itertuples(index=False)}
        r = D["EYE"].rows
        keys |= {(int(e), 2, s_, int(st), v) for e, s_, st, v in
                 r[r["exp"].isin([1, 3])][["exp", "sub", "stim", "video"]].itertuples(index=False)}
        keys = sorted(keys)
        out = Parallel(n_jobs=min(N_JOBS, 12))(delayed(_sal_record)(e, ses, sub, st, vids[v]["nb"], T[v])
                                               for e, ses, sub, st, v in keys)
        B = {"bins": {k: o[0] for k, o in zip(keys, out) if o is not None}}
        # temporal alignment: mean z-scored gaze of all attentive viewers vs the predicted trace
        al = []
        info_all = json.load(open(os.path.join(CACHE_SAL, "video_info.json")))
        for v in vids:
            # search range: the length difference between the online version and the recording + 5 s,
            # in both directions (an intro in the online version appears as a negative lag)
            dmax = abs(info_all[v]["duration_s"] - vids[v]["nb"] * BIN_S) + 5
            lags = np.arange(-int(dmax * 4), int(dmax * 4) + 1) * 8          # 0.25-s steps (32 Hz)
            Sfull = SR.trace_32hz(v, int(min(info_all[v]["duration_s"], SR.MAX_S) * (FS // EYE_DS)))
            G = [o[1] for k, o in zip(keys, out) if o is not None and k[4] == v and k[1] == QUIZ_SESSION[k[0]]]
            G = np.stack(G).astype(float)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                Z = (G - np.nanmean(G, 1, keepdims=True)) / np.nanstd(G, 1, keepdims=True)
                m = np.nanmean(Z, 0)                                   # (n, 2)
            S = Sfull

            def rlag(L_):
                rr = []
                for a in (0, 1):
                    # L_ > 0: gaze at t + L_ vs prediction at t; L_ < 0: gaze at t vs prediction at t - L_
                    x, y = (m[L_:, a], S[:, a]) if L_ >= 0 else (m[:, a], S[-L_:, a])
                    n_ = min(len(x), len(y))
                    x, y = x[:n_], y[:n_]
                    ok = ~np.isnan(x) & ~np.isnan(y)
                    rr.append(np.corrcoef(x[ok], y[ok])[0, 1] if ok.sum() > 100 else np.nan)
                return np.nanmean(rr)
            rl = np.array([rlag(int(L_)) for L_ in lags])
            j = int(np.nanargmax(rl))
            info = info_all[v]
            al.append({"video": v, "recording_s": vids[v]["nb"] * BIN_S, "youtube_s": info["duration_s"],
                       "covered_s": float(np.sum(~np.isnan(T[v][:, 0])) / (FS // EYE_DS)),
                       "lag_search_s": float(dmax),
                       "r_lag0": rl[lags == 0][0], "best_lag_s": lags[j] / (FS // EYE_DS), "r_best": rl[j],
                       "n_viewers": len(G)})
        B["alignment"] = pd.DataFrame(al)
        with open(p, "wb") as fh:
            pickle.dump(B, fh, protocol=4)
    bins = B["bins"]
    for dn in ("EYE", "MM"):
        ds = D[dn]
        r = ds.rows
        SAL = np.full((len(WINDOWS), len(r)), np.nan)
        for i, (e, s_, st, v) in enumerate(r[["exp", "sub", "stim", "video"]].itertuples(index=False)):
            b = bins.get((int(e), QUIZ_SESSION[int(e)], s_, int(st), v))
            if b is None:
                continue
            for wi, k in enumerate(ds.videos[v]["k"]):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    SAL[wi, i] = np.nanmean(b[:k])
        ds.SAL = SAL
    # validity: attentive (session 1) vs distracted (session 2) viewing, Exp 1 and 3, full video
    vr = []
    for (e, ses, sub, st, v), b in bins.items():
        if e in (1, 3):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                vr.append({"exp": e, "ses": ses, "sub": sub, "video": v, "isc_sal": np.nanmean(b)})
    vr = pd.DataFrame(vr)
    val = []
    for e, g in vr.groupby("exp"):
        m = g.groupby(["sub", "ses"])["isc_sal"].mean().unstack().dropna()
        t, pv = stats.ttest_rel(m[1], m[2])
        val.append({"exp": e, "n": len(m), "attend_mean": m[1].mean(), "distract_mean": m[2].mean(),
                    "t": t, "p": pv, "cohen_dz": (m[1] - m[2]).mean() / (m[1] - m[2]).std(ddof=1)})
    val = pd.DataFrame(val)
    val.to_csv(os.path.join(TAB, "saliency_validity.csv"), index=False)
    B["alignment"].to_csv(os.path.join(TAB, "saliency_alignment.csv"), index=False)
    # agreement with gaze ISC against all other viewers (development rows, within video)
    ds = D["EYE"]
    dev = (ds.rows["role"] == "dev").values
    ag = []
    for wi in (W15, W100):
        gi = build_X(ds, wi, np.zeros(len(dev), bool), dev, ["isc_gaze"], "conv")[:, 0]
        rr, nn = [], []
        for c in np.unique(ds.rows["cell"].values[dev]):
            m = dev & (ds.rows["cell"].values == c) & ~np.isnan(gi) & ~np.isnan(ds.SAL[wi])
            if m.sum() >= 5:
                rr.append(np.arctanh(np.clip(_r(gi[m], ds.SAL[wi][m]), -0.999, 0.999)))
                nn.append(m.sum() - 3)
        ag.append({"window": WINDOWS[wi], "cells": len(rr),
                   "r_within_video_with_gaze_isc": float(np.tanh(np.average(rr, weights=nn))),
                   "mean_isc_sal": float(np.nanmean(ds.SAL[wi][dev])),
                   "mean_isc_gaze": float(np.nanmean(gi[dev]))})
    pd.DataFrame(ag).to_csv(os.path.join(TAB, "saliency_agreement.csv"), index=False)
    log(val.round(3).to_string())
    log(B["alignment"].round(3).to_string())
    return B


ANALYSIS_REGISTER = [
    # (id, analysis, status, where); 'planned' = written down before the validation subset of the
    # original 70/30 split was evaluated (internal plan, not publicly registered)
    ("A1", "Primary hypotheses P1-P4: ridge, new learners + new videos, 15 s and full video, learner-level permutation, Holm", "planned; tested with the final metric on the pooled sample", "Results; Table 4"),
    ("A2", "Early vs full video: non-inferiority, margin -0.10, fixed sequence 75 -> 50 -> 25 % -> 15 s", "planned (learner bootstrap)", "Fig. S2; output tables"),
    ("A3", "Experiment 5 condition-shift test", "planned", "output tables only"),
    ("A4", "Validation schemes T1-T4 and random rows; modality and baseline comparisons", "planned", "Tables 3, 5; Tables S6-S7"),
    ("A5", "Within-video r as metric (no outcome normalisation); permutation of the reported statistic", "deviation from plan", "Method; Table S2"),
    ("A6", "Learner x video bootstrap as interval for held-out videos", "deviation from plan", "Method; Tables 3-5"),
    ("A7", "All labelled learners pooled; 70/30 split results reported separately", "deviation from plan", "Table S16"),
    ("A8", "Mixed models: between- vs within-learner associations", "exploratory", "Table S10"),
    ("A9", "Refits excluding Experiment 1 or recordings with > 50 % track loss; cohort dependence", "exploratory", "Fig. 4b; Table S12"),
    ("A10", "Simulation of validation leakage and interval coverage", "exploratory (methods)", "Fig. 2; Tables S18-S19"),
    ("A11", "Extended features and algorithms (original 70 % development sample)", "exploratory", "Results (one sentence); output tables"),
    ("A12", "CorrCA filters refitted without each test video", "exploratory (sensitivity)", "Supplement S5.1"),
    ("A13", "Uncertainty decomposition; random-effects meta-analysis with Q-profile interval for tau; sign-flip tests; leave-one-video-out", "exploratory", "Table 4; Figs. S4-S5; Table S11"),
    ("A14", "Block-standardised pooling of out-of-fold predictions", "exploratory (sensitivity)", "Table S2"),
    ("A15", "Reference-viewer dose-response with synchrony and normalisation varied separately; archived references", "exploratory", "Fig. 5; Table S13"),
    ("A16", "Feature and predictor reliability by observation time (unequal-length correction); attenuation-expected accuracy", "exploratory", "Fig. 3b; Fig. S3; Table S4"),
    ("A17", "Absolute-score estimand", "exploratory", "Table S8"),
    ("A18", "At-risk classification and decision curves", "exploratory", "Table S9"),
    ("A19", "Cost-based decision example (pre-test vs physiology, Experiment 1)", "exploratory", "output tables only"),
    ("A20", "Precision planning (learners x videos)", "exploratory", "Fig. 6; Table S17"),
    ("A21", "Reference-viewer dose-response for the first 15 s; archived references", "exploratory (computed with A15)", "Fig. 5; Table S13"),
    ("A22", "Saliency model (DeepGaze IIE) as a synthetic reference viewer (gaze-ISC analogue only; global scaling); predicted trace sampled at 10 fps in the first 15 s (primary; the 2-fps samples of the first 15 s are not analysed) and 2 fps thereafter; no time offsets (lag search reported as a diagnostic only); sensitivity analysis without Enzyme", "exploratory; added after the primary analyses, specified before being run, run once", "Supplement S5.4; Table S14"),
    ("A23", "Self-referenced normalisation of reference-free features (learner's other videos, including later ones: not deployable)", "exploratory; added after the primary analyses, specified before being run, run once", "Supplement S5.4; Table S14"),
]


def run_extended_analyses(D, full, PR, res, ni_rows, mask_for, rel, bk):
    """Extended (exploratory) analyses.  Returns a dict of DataFrames (also written to TAB)."""
    log("Section 16: extended analyses (exploratory)")
    out = {}
    MAIN = [("EYE", "Eye", EYE_ALL), ("MM", "All (Eye+EEG+HR)", EYE_ALL + EEG_ALL + HR_ALL)]

    # R1 uncertainty decomposition
    ud = []
    for dn, f, _ in MAIN:
        rows = D[dn].rows
        m = mask_for((dn, f))
        for sch in ("T1", "T3"):
            P = PR[(dn, f, sch, "ridge", "dg")]
            for wi, w in enumerate(WINDOWS):
                oL = rwv(P[:, wi], rows, m, n_boot=N_BOOT2, seed=SEED + 31)
                oV = rwv(P[:, wi], rows, m, n_boot=N_BOOT2, seed=SEED + 32, video_only=True)
                oB = rwv(P[:, wi], rows, m, n_boot=N_BOOT2, seed=SEED + 11, two_way=True)
                vl, vv = oL["z_se_boot"] ** 2, oV["z_se_boot"] ** 2
                ud.append({"dataset": dn, "features": f, "scheme": sch, "window": w, "r": oL["r"],
                           "n_learners": oL["n_learners"], "n_videos": int(rows["video"][m].nunique()),
                           "learner_lo": oL["r_lo"], "learner_hi": oL["r_hi"], "video_lo": oV["r_lo"],
                           "video_hi": oV["r_hi"], "two_way_lo": oB["r_lo"], "two_way_hi": oB["r_hi"],
                           "z_se_learner": oL["z_se_boot"], "z_se_video": oV["z_se_boot"],
                           "z_se_two_way": oB["z_se_boot"], "video_share_of_variance": vv / (vl + vv),
                           "two_way_width_ratio": (oB["r_hi"] - oB["r_lo"]) / (oL["r_hi"] - oL["r_lo"])})
    out["uncertainty_decomposition"] = pd.DataFrame(ud)

    # R2 random-effects meta-analysis across videos + R3 video-level inference + LOVO
    vm, pv, vli, lv = [], [], [], []
    for dn, f, _ in MAIN:
        rows = D[dn].rows
        m = mask_for((dn, f))
        for sch in ("T1", "T3"):
            P = PR[(dn, f, sch, "ridge", "dg")]
            for wi in (W15, 2, W100):
                t = per_video(P[:, wi], rows, m)
                pv.append(t.assign(dataset=dn, features=f, scheme=sch, window=WINDOWS[wi]))
                meta = reml_meta(t["z"], t["z_se"] ** 2)
                lovo = [np.tanh(np.mean(np.arctanh(rwv(P[:, wi], rows, m & (rows["video"].values != v),
                                                       n_boot=0)["r_rep"]))) for v in t["video"]]
                r_all = rwv(P[:, wi], rows, m, n_boot=0)["r"]
                lv += [{"dataset": dn, "features": f, "scheme": sch, "window": WINDOWS[wi], "video_omitted": v,
                        "n_learners_omitted_video": int(n_), "r_without_video": rr, "r_all_videos": r_all,
                        "change": rr - r_all} for v, n_, rr in zip(t["video"], t["n_learners"], lovo)]
                vm.append({"dataset": dn, "features": f, "scheme": sch, "window": WINDOWS[wi], **meta,
                           "r_pooled": rwv(P[:, wi], rows, m, n_boot=0)["r"],
                           "lovo_min": float(np.min(lovo)), "lovo_max": float(np.max(lovo)),
                           "lovo_min_video": t["video"].iloc[int(np.argmin(lovo))],
                           "n_videos_r_positive": int((t["r"] > 0).sum())})
                if sch == "T3" and wi in (W15, W100):
                    hyp = {("EYE", W15): "P1", ("EYE", W100): "P2", ("MM", W15): "P3", ("MM", W100): "P4"}[(dn, wi)]
                    tt = stats.ttest_1samp(t["z"], 0, alternative="greater")
                    vli.append({"hypothesis": hyp, "dataset": dn, "features": f, "window": WINDOWS[wi],
                                "k_videos": len(t), "mean_r_unweighted": float(np.tanh(t["z"].mean())),
                                "n_videos_r_positive": int((t["r"] > 0).sum()),
                                "p_sign_flip_one_sided": sign_flip_p(t["z"].values),
                                "t_videos": float(tt.statistic), "p_t_one_sided": float(tt.pvalue),
                                "p_re_meta_one_sided": meta["p_re_one_sided"]})
    out["video_meta_analysis"] = pd.DataFrame(vm)
    out["video_level_estimates"] = pd.concat(pv, ignore_index=True)
    out["leave_one_video_out"] = pd.DataFrame(lv)
    vli = pd.DataFrame(vli)
    vli["p_sign_flip_holm"] = holm(vli["p_sign_flip_one_sided"].values)
    out["video_level_inference"] = vli

    # R4 non-inferiority margin sensitivity (learner and two-way bootstrap)
    nm = []
    for dn, f, sch in (("EYE", "Eye", "T3"), ("EYE", "Eye", "T1"), ("MM", "All (Eye+EEG+HR)", "T3"),
                       ("MM", "All (Eye+EEG+HR)", "T1")):
        P = PR[(dn, f, sch, "ridge", "dg")]
        m = mask_for((dn, f))
        for wi in (3, 2, 1, 0):
            oL = rwv(P[:, wi], D[dn].rows, m, P[:, W100])
            o2 = rwv(P[:, wi], D[dn].rows, m, P[:, W100], n_boot=N_BOOT2, two_way=True, seed=SEED + 11)
            nm.append({"dataset": dn, "features": f, "scheme": sch, "window": WINDOWS[wi], "delta_r": oL["delta"],
                       "lo95_one_sided_learner": oL["d_lo_one_sided"], "lo95_one_sided_two_way": o2["d_lo_one_sided"],
                       "tipping_margin_learner": -oL["d_lo_one_sided"], "tipping_margin_two_way": -o2["d_lo_one_sided"]})
    nm = pd.DataFrame(nm)
    for boot in ("learner", "two_way"):
        for mg in (0.05, 0.10, 0.15, 0.20):
            col = f"NI_{boot}_m{int(mg * 100):02d}"
            nm[col] = nm[f"lo95_one_sided_{boot}"] > -mg
            # fixed sequence 75 -> 50 -> 25 % -> 15 s within each model/scheme
            nm[col] = nm.groupby(["dataset", "scheme"])[col].cummin()
    out["noninferiority_margin_sensitivity"] = nm

    # R5 cohort dependence
    cd = []
    relx = rel.set_index("exp")
    for dn, f, _ in MAIN:
        rows = D[dn].rows
        m = mask_for((dn, f))
        for wi in (W15, W100):
            for e in sorted(rows["exp"][m].unique()):
                me = m & (rows["exp"].values == e)
                o3 = rwv(PR[(dn, f, "T3", "ridge", "dg")][:, wi], rows, me, n_boot=500)
                o3b = rwv(PR[(dn, f, "T3", "ridge", "dg")][:, wi], rows, me, n_boot=N_BOOT2, two_way=True,
                          seed=SEED + 11)
                o4 = rwv(PR[(dn, f, "T4", "ridge", "dg")][:, wi], rows, me, n_boot=500)
                kr = relx.loc[e, "mean_KR20"]
                ysd = rows[me].groupby("cell")["y"].std().mean()
                cd.append({"dataset": dn, "features": f, "window": WINDOWS[wi], "experiment": e,
                           "condition": CONDITION[e], "n_learners": o3["n_learners"],
                           "r_T3": o3["r"], "r_T3_lo": o3["r_lo"], "r_T3_hi": o3["r_hi"],
                           "r_T3_lo2": o3b["r_lo"], "r_T3_hi2": o3b["r_hi"],
                           "r_T4_test_cohort": o4["r"], "r_T4_lo": o4["r_lo"], "r_T4_hi": o4["r_hi"],
                           "quiz_KR20": kr, "quiz_ICC_single_video": relx.loc[e, "ICC_single_video"],
                           "within_video_sd_prop_correct": ysd,
                           "r_T3_disattenuated_KR20": o3["r"] / np.sqrt(kr) if kr > 0 else np.nan})
    cd = pd.DataFrame(cd)
    out["cohort_dependence"] = cd
    # training vs evaluation contribution of Exp 1 (eye model, T3, rows of Exps 3 and 4)
    rows = D["EYE"].rows
    m34 = mask_for(("EYE", "Eye")) & np.isin(rows["exp"].values, [3, 4])
    ce = []
    for wi in (W15, W100):
        Pa, Pb = PR[("EYE", "Eye", "T3", "ridge", "dg")][:, wi], PR[("EYE", "Eye [excl. Exp 1]", "T3", "ridge", "dg")][:, wi]
        o = rwv(Pa, rows, m34, Pb)
        o2 = rwv(Pa, rows, m34, Pb, n_boot=N_BOOT2, two_way=True, seed=SEED + 11)
        oa = rwv(PR[("EYE", "Eye", "T3", "ridge", "dg")][:, wi], rows, mask_for(("EYE", "Eye")))
        ce.append({"window": WINDOWS[wi], "r_all_rows_trained_with_exp1": oa["r"],
                   "r_exp34_rows_trained_with_exp1": o["r"], "r_exp34_rows_trained_without_exp1": o["r2"],
                   "delta_training_contribution": o["delta"], "delta_lo": o["d_lo"], "delta_hi": o["d_hi"],
                   "delta_lo2": o2["d_lo"], "delta_hi2": o2["d_hi"]})
    out["exp1_training_vs_evaluation"] = pd.DataFrame(ce)
    # Exp 1: does the eye prediction track pre-video domain knowledge?
    e1 = mask_for(("EYE", "Eye")) & (rows["exp"].values == 1) & ~np.isnan(rows["domain"].values)
    dk = []
    for wi in (W15, W100):
        p = np.nanmean(PR[("EYE", "Eye", "T3", "ridge", "dg")][:, wi], 0)
        g = _cell_groups(rows, e1)
        dk.append({"window": WINDOWS[wi],
                   "r_pred_with_domain_test": float(wcell_r_batch(np.ones((1, len(rows))), p[None],
                                                                  np.nan_to_num(rows["domain"].values), g)[0, 0]),
                   "r_pred_with_quiz": float(wcell_r_batch(np.ones((1, len(rows))), p[None],
                                                           np.nan_to_num(rows["y"].values), g)[0, 0]),
                   "r_domain_with_quiz": float(wcell_r_batch(np.ones((1, len(rows))), np.nan_to_num(rows["domain"].values)[None],
                                                             np.nan_to_num(rows["y"].values), g)[0, 0])})
    out["exp1_domain_knowledge"] = pd.DataFrame(dk)

    # R6 reference-viewer dose-response (learner x video intervals).  'both': synchrony and
    # per-video normalisation from N viewers; 'synchrony only' / 'normalization only': N viewers
    # for one role, all available viewers for the other.
    rc, rf = [], []
    for dn, f, fm, f0 in (("EYE", "Eye", "Eye, {} reference viewers", "Reference-free eye (no other viewers)"),
                          ("MM", "All (Eye+EEG+HR)", "All, {} reference viewers", "Reference-free physiology (no other viewers)")):
        rows = D[dn].rows
        dev = (rows["role"] == "dev").values
        nref = np.median([((rows["cell"].values == c) & dev).sum() * 0.8 for c in np.unique(rows["cell"][dev])])
        for wi in (W15, W100):
            g = lambda nm_, mode="dg": res[(res["dataset"] == dn) & (res["features"] == nm_) & (res["scheme"] == "T3")
                                           & (res["window"] == WINDOWS[wi]) & (res["model"] == "ridge") & (res["mode"] == mode)]
            h = g(f)
            r_all = h["r"].iloc[0]
            r0 = g(f0, "conv")["r"].iloc[0]
            for mech, suffix in (("both", ""), ("synchrony only", " [synchrony only]"),
                                 ("normalization only", " [normalization only]")):
                pts = []
                for mm in REF_SIZES:
                    q = g(fm.format(mm) + suffix)
                    if len(q):
                        pts.append((mm, q["r"].iloc[0], q["r_lo2"].iloc[0], q["r_hi2"].iloc[0]))
                for mm, rr, lo, hi in pts + [(nref, r_all, h["r_lo2"].iloc[0], h["r_hi2"].iloc[0])]:
                    rc.append({"dataset": dn, "window": WINDOWS[wi], "mechanism": mech, "reference_viewers": mm,
                               "r": rr, "r_lo2": lo, "r_hi2": hi, "all_available": bool(mm == nref)})
                if not pts:
                    continue
                ms_, rs_ = np.array([p_[0] for p_ in pts]), np.array([p_[1] for p_ in pts])
                fit = reference_dose_response(ms_, rs_, r0, r_all)
                o_ = np.argsort(ms_)
                within = (rs_[o_] >= 0.9 * r_all)[::-1].cumprod()[::-1].astype(bool)
                fit["m_plateau"] = float(ms_[o_][within][0]) if within.any() else np.nan
                ar = g(fm.split(",")[0] + ", archived references (other cohorts)")
                rf.append({"dataset": dn, "window": WINDOWS[wi], "mechanism": mech, "r_reference_free": r0,
                           "median_reference_viewers_all": nref, "r_all_references": r_all,
                           "r_archived_other_cohort_references": ar["r"].iloc[0] if len(ar) else np.nan,
                           "r_archived_lo2": ar["r_lo2"].iloc[0] if len(ar) else np.nan,
                           "r_archived_hi2": ar["r_hi2"].iloc[0] if len(ar) else np.nan, **fit})
    out["reference_viewer_curve"] = pd.DataFrame(rc)
    out["reference_viewer_model"] = pd.DataFrame(rf)

    # R7 feature reliability as a function of observation time (Spearman-Brown corrected for
    # halves of unequal length, e.g. 5 s vs 10 s for the 15-s window; see spearman_brown_unequal)
    fr = []
    for dn, feats in (("EYE", EYE_ALL + EYE_DENS + ["isc_gaze_lag"]), ("MM", EEG_ALL + HR_ALL)):
        dsf = full[dn]
        rows = dsf.rows
        dev = (rows["role"] == "dev").values
        none = np.zeros(len(rows), bool)
        for wi, w in enumerate(WINDOWS):
            k1, k2 = half_lengths(dsf, wi)
            F1, P1 = dsf.window_segment_features(wi, 0)
            F2, P2 = dsf.window_segment_features(wi, 1)
            X1 = build_X(dsf, wi, none, dev, feats, "dg", F=F1, PW=P1)
            X2 = build_X(dsf, wi, none, dev, feats, "dg", F=F2, PW=P2)
            for j, f in enumerate(feats):
                rr = _r(X1[dev, j], X2[dev, j])
                fr.append({"dataset": dn, "feature": f, "window": w,
                           "group": ("synchrony" if f in ALL_SYNC + EYE_DENS + ["isc_gaze_lag"] else
                                     "EEG spectral" if f in EEG_SPEC else "heart rate" if f in HR_RAW else
                                     "oculomotor/pupil"),
                           "half_bins": f"{k1:g}/{k2:g}", "split_half_r": rr,
                           "spearman_brown": spearman_brown_unequal(rr, k1, k2)})
    fr = pd.DataFrame(fr)
    out["feature_reliability_by_window"] = fr
    out["feature_reliability_by_window_summary"] = (fr.groupby(["dataset", "group", "window"])["spearman_brown"]
                                                    .median().unstack("window")[WINDOWS].reset_index())

    # R7b reliability of the model's composite prediction and attenuation-expected accuracy.
    # The ridge weights of each window (fitted on all development rows) are applied to the
    # first- and second-half features of that window; the corrected correlation of the two
    # composite scores is the reliability of the predictor.  Assuming that the true score
    # measured by the predictor is the same construct in every window, the observed accuracy
    # scales with sqrt(reliability): r_expected(w) = r_obs(100 %) * sqrt(rel(w) / rel(100 %)).
    att = []
    for dn, f, feats in MAIN:
        dsf = full[dn]
        rows = dsf.rows
        dev = (rows["role"] == "dev").values
        none = np.zeros(len(rows), bool)
        yz = rows["yz"].values
        ok = dev & ~np.isnan(yz)
        pid = rows["pid"].values
        rel_w = {}
        for wi, w in enumerate(WINDOWS):
            k1, k2 = half_lengths(dsf, wi)
            X = build_X(dsf, wi, none, dev, feats, "dg")
            halves = []
            for half in (0, 1):
                Fh, Ph = dsf.window_segment_features(wi, half)
                Xh = build_X(dsf, wi, none, dev, feats, "dg", F=Fh, PW=Ph)
                halves.append(ridge_fit_predict(X[ok], yz[ok], pid[ok], Xh[ok]))
            r12 = _r(halves[0], halves[1])
            u, inv = np.unique(pid[ok], return_inverse=True)
            rng = np.random.default_rng(SEED + 53)
            bs = []
            for _ in range(500):
                take = np.concatenate([np.where(inv == i)[0] for i in rng.integers(0, len(u), len(u))])
                bs.append(spearman_brown_unequal(_r(halves[0][take], halves[1][take]), k1, k2))
            rel_w[w] = spearman_brown_unequal(r12, k1, k2)
            att.append({"dataset": dn, "features": f, "window": w, "half_bins": f"{k1:g}/{k2:g}", "split_half_r": r12,
                        "composite_reliability": rel_w[w],
                        "composite_reliability_lo": float(np.nanpercentile(bs, 2.5)),
                        "composite_reliability_hi": float(np.nanpercentile(bs, 97.5))})
        r100 = res[(res["dataset"] == dn) & (res["features"] == f) & (res["scheme"] == "T3") & (res["model"] == "ridge")
                   & (res["mode"] == "dg") & (res["window"] == "100%")]["r"].iloc[0]
        for a_ in att:
            if a_["dataset"] != dn:
                continue
            g = res[(res["dataset"] == dn) & (res["features"] == f) & (res["scheme"] == "T3") & (res["model"] == "ridge")
                    & (res["mode"] == "dg") & (res["window"] == a_["window"])].iloc[0]
            a_["r_observed_T3"] = g["r"]
            a_["r_observed_lo2"], a_["r_observed_hi2"] = g["r_lo2"], g["r_hi2"]
            a_["r_expected_from_reliability"] = r100 * np.sqrt(max(a_["composite_reliability"], 0) / rel_w["100%"])
            loss = r100 - a_["r_observed_T3"]
            a_["share_of_loss_explained_by_reliability"] = ((r100 - a_["r_expected_from_reliability"]) / loss
                                                            if loss > 0.02 else np.nan)
    out["attenuation_by_reliability"] = pd.DataFrame(att)

    # R8 practical utility: decision curves (logistic at-risk model) and flagging accuracy (ridge)
    du, dc = [], []
    for dn, f, feats in MAIN:
        rows = D[dn].rows
        m = mask_for((dn, f))
        pr = cv_predict(D[dn], feats, "T3", model="logit", windows=[W15, W100])
        for wi in (W15, W100):
            ok = m & ~np.isnan(pr[wi]) & ~np.isnan(rows["risk"].values.astype(float))
            yb, pp = rows["risk"].values[ok].astype(int), pr[wi][ok]
            prev = yb.mean()
            for pt in np.round(np.arange(0.10, 0.61, 0.05), 2):
                tp, fp_ = np.sum((pp >= pt) & (yb == 1)), np.sum((pp >= pt) & (yb == 0))
                n = len(yb)
                dc.append({"dataset": dn, "window": WINDOWS[wi], "threshold": pt,
                           "net_benefit_model": tp / n - fp_ / n * pt / (1 - pt),
                           "net_benefit_flag_all": prev - (1 - prev) * pt / (1 - pt), "net_benefit_flag_none": 0.0})
            # flag the predicted bottom third within each video (ridge, mean over repeats)
            p = np.nanmean(PR[(dn, f, "T3", "ridge", "dg")][:, wi], 0)
            ok2 = m & ~np.isnan(p) & ~np.isnan(rows["risk"].values.astype(float))
            flag = (pd.Series(p[ok2]).groupby(rows["cell"].values[ok2]).rank(pct=True).values <= 1 / 3)
            yr = rows["risk"].values[ok2].astype(int)
            pid = rows["pid"].values[ok2]
            u, inv = np.unique(pid, return_inverse=True)
            rng = np.random.default_rng(SEED + 41)

            def acc(idx):
                fl, yy = flag[idx], yr[idx]
                return {"sensitivity": fl[yy == 1].mean(), "specificity": 1 - fl[yy == 0].mean(),
                        "PPV": yy[fl].mean(), "NPV": 1 - yy[~fl].mean()}
            est = acc(np.arange(len(yr)))
            bs = pd.DataFrame([acc(np.concatenate([np.where(inv == i)[0] for i in rng.integers(0, len(u), len(u))]))
                               for _ in range(1000)])
            row = {"dataset": dn, "window": WINDOWS[wi], "n": int(ok2.sum()), "base_rate": yr.mean()}
            for k_, v_ in est.items():
                row[k_], row[k_ + "_lo"], row[k_ + "_hi"] = v_, *np.nanpercentile(bs[k_], [2.5, 97.5])
            du.append(row)
    out["decision_curve"] = pd.DataFrame(dc)
    out["flagging_accuracy"] = pd.DataFrame(du)

    # R8b decision example with explicit costs.  Scenario: after each video, learners flagged
    # as likely to be in the bottom third of viewers receive a short targeted review.  Missing
    # a learner who needs the review (false negative) is assumed to cost DECISION_COST_RATIO
    # times as much as an unnecessary review (false positive), so flagging is worthwhile above
    # the risk threshold p_t = 1 / (1 + ratio).  Strategies are compared on Experiment 1, the
    # only cohort with a pre-video knowledge test (new learners, T1 within Exp 1; logistic
    # at-risk models; out-of-fold probabilities averaged over CV repeats).
    dfile = os.path.join(CACHE_M, "decision_example.pkl")
    ds = D["EYE"]
    rows = ds.rows
    m_e1 = eval_mask(ds, "E1:")
    strategies = [("Pre-video knowledge test", ["domain"], W100), ("Eye tracking, first 15 s", EYE_ALL, W15),
                  ("Eye tracking, full video", EYE_ALL, W100),
                  ("Pre-test + eye tracking, full video", ["domain"] + EYE_ALL, W100)]
    if os.path.exists(dfile) and not FORCE:
        with open(dfile, "rb") as fh:
            DP = pickle.load(fh)
    else:
        log("Decision example (Exp 1, logistic at-risk models)")
        outs = Parallel(n_jobs=N_JOBS)(delayed(run_config)(ds, feats, "T1", model="logit", rows_mask=m_e1, reps=[rp])
                                       for _, feats, _ in strategies for rp in range(N_REP_T1))
        DP = {}
        for j, (nm, _, wi) in enumerate(strategies):
            DP[nm] = np.nanmean(np.concatenate(outs[j * N_REP_T1:(j + 1) * N_REP_T1])[:, wi], 0)
        with open(dfile, "wb") as fh:
            pickle.dump(DP, fh)
    ok = m_e1 & ~np.isnan(rows["risk"].values.astype(float))
    for v in DP.values():
        ok &= ~np.isnan(v)
    yb = rows["risk"].values[ok].astype(int)
    pid = rows["pid"].values[ok]
    u, inv = np.unique(pid, return_inverse=True)
    idx_l = [np.where(inv == i)[0] for i in range(len(u))]

    def nb(pp, yy, pt):
        n = len(yy)
        return np.sum((pp >= pt) & (yy == 1)) / n - np.sum((pp >= pt) & (yy == 0)) / n * pt / (1 - pt)
    pt0 = 1 / (1 + DECISION_COST_RATIO)
    rng = np.random.default_rng(SEED + 61)
    boots = [np.concatenate([idx_l[i] for i in rng.integers(0, len(u), len(u))]) for _ in range(1000)]
    de, dcurve = [], []
    strat = [("Review all learners", None), ("Review no one", None)] + [(nm, DP[nm][ok]) for nm, _, _ in strategies]
    for nm, pp in strat:
        def stat(ix, pt=pt0):
            if nm == "Review all learners":
                return yb[ix].mean() - (1 - yb[ix].mean()) * pt / (1 - pt)
            if nm == "Review no one":
                return 0.0
            return nb(pp[ix], yb[ix], pt)
        est = stat(np.arange(len(yb)))
        bs = np.array([stat(b) for b in boots])
        ref = np.array([nb(DP["Pre-video knowledge test"][ok][b], yb[b], pt0) for b in boots])
        flagged = (np.ones(len(yb), bool) if nm == "Review all learners" else np.zeros(len(yb), bool)
                   if nm == "Review no one" else pp >= pt0)
        de.append({"strategy": nm, "threshold": pt0, "cost_ratio_fn_to_fp": DECISION_COST_RATIO,
                   "n_rows": int(len(yb)), "n_learners": int(len(u)), "base_rate": float(yb.mean()),
                   "net_benefit": est, "net_benefit_lo": float(np.percentile(bs, 2.5)),
                   "net_benefit_hi": float(np.percentile(bs, 97.5)),
                   "net_benefit_per_100": 100 * est,
                   "reviews_per_100": 100 * flagged.mean(),
                   "at_risk_reached_per_100": 100 * np.mean(flagged & (yb == 1)),
                   "at_risk_missed_per_100": 100 * np.mean(~flagged & (yb == 1)),
                   "unnecessary_reviews_per_100": 100 * np.mean(flagged & (yb == 0)),
                   "delta_vs_pretest": est - nb(DP["Pre-video knowledge test"][ok], yb, pt0),
                   "delta_vs_pretest_lo": float(np.percentile(bs - ref, 2.5)),
                   "delta_vs_pretest_hi": float(np.percentile(bs - ref, 97.5))})
        for pt in np.round(np.arange(0.10, 0.51, 0.025), 3):
            dcurve.append({"strategy": nm, "threshold": pt, "cost_ratio_fn_to_fp": (1 - pt) / pt,
                           "net_benefit": stat(np.arange(len(yb)), pt)})
    de = pd.DataFrame(de)
    for c in ("net_benefit_lo", "net_benefit_hi", "delta_vs_pretest", "delta_vs_pretest_lo", "delta_vs_pretest_hi"):
        de[c.replace("net_benefit", "net_benefit_per_100").replace("delta_vs_pretest", "delta_vs_pretest_per_100")] = 100 * de[c]
    out["decision_example"] = de
    out["decision_example_curve"] = pd.DataFrame(dcurve)

    # R9 precision planning for future validation studies
    pp_ = []
    udf = out["uncertainty_decomposition"]
    for dn, f, _ in MAIN:
        for wi in (W15, W100):
            u_ = udf[(udf["dataset"] == dn) & (udf["scheme"] == "T3") & (udf["window"] == WINDOWS[wi])].iloc[0]
            nL0, nV0 = u_["n_learners"], u_["n_videos"]
            vl, vv = u_["z_se_learner"] ** 2, u_["z_se_video"] ** 2
            for nL in (int(nL0), 100, 200, 400, 800):
                for nV in (int(nV0), 20, 40, 80):
                    se = np.sqrt(vl * nL0 / nL + vv * nV0 / nV)
                    pp_.append({"dataset": dn, "window": WINDOWS[wi], "n_learners": nL, "n_videos": nV,
                                "z_se": se, "ci95_halfwidth_z": 1.96 * se,
                                "ci95_halfwidth_r_at_observed": (np.tanh(np.arctanh(u_["r"]) + 1.96 * se)
                                                                 - np.tanh(np.arctanh(u_["r"]) - 1.96 * se)) / 2,
                                "mde_r_80pct_power_one_sided": np.tanh((stats.norm.ppf(0.95) + stats.norm.ppf(0.8)) * se),
                                "current_design": nL == int(nL0) and nV == int(nV0)})
            se_l = np.sqrt(vl)
            pp_.append({"dataset": dn, "window": WINDOWS[wi], "n_learners": int(nL0), "n_videos": -1,
                        "z_se": se_l, "ci95_halfwidth_z": 1.96 * se_l, "ci95_halfwidth_r_at_observed": np.nan,
                        "mde_r_80pct_power_one_sided": np.tanh((stats.norm.ppf(0.95) + stats.norm.ppf(0.8)) * se_l),
                        "current_design": True})
    out["precision_planning"] = pd.DataFrame(pp_)
    # R9b learners needed for a target 95 % CI half-width of r, as a function of the number of
    # videos (same variance model; infinite when the video component alone exceeds the target)
    req = []
    for dn, f, _ in MAIN:
        u_ = udf[(udf["dataset"] == dn) & (udf["scheme"] == "T3") & (udf["window"] == "100%")].iloc[0]
        nL0, nV0, z0 = u_["n_learners"], u_["n_videos"], np.arctanh(u_["r"])
        vl, vv = u_["z_se_learner"] ** 2, u_["z_se_video"] ** 2
        for h in (0.05, 0.10, 0.15):
            # half-width on the r scale -> required SE on the z scale (symmetric around z0)
            from scipy.optimize import brentq
            se_t = brentq(lambda s_: (np.tanh(z0 + 1.96 * s_) - np.tanh(z0 - 1.96 * s_)) / 2 - h, 1e-6, 2)
            for nV in (5, 8, 10, 15, 20, 30, 40, 60, 80, 120, 160, 200):
                rest = se_t ** 2 - vv * nV0 / nV
                req.append({"dataset": dn, "target_halfwidth_r": h, "n_videos": nV, "r_assumed": u_["r"],
                            "learners_required": float(np.ceil(vl * nL0 / rest)) if rest > 0 else np.inf,
                            "min_videos_any_n_learners": float(np.ceil(vv * nV0 / se_t ** 2))})
    out["precision_requirements"] = pd.DataFrame(req)

    # R11 pooling of out-of-fold predictions within a cell.  In T3 the predictions for one
    # video come from five fold models (one per learner fold), which may differ in location
    # and scale.  The primary metric pools them; as a check, predictions are standardised
    # within each test block (video x learner fold) before pooling, which removes any
    # between-model location/scale differences.
    bp = []
    for dn, f, _ in MAIN:
        rows = D[dn].rows
        m = mask_for((dn, f))
        P = PR[(dn, f, "T3", "ridge", "dg")]
        for wi in (W15, W100):
            Pz = np.full(P[:, wi].shape, np.nan)
            for rep in range(P.shape[0]):
                for _, te, _ in make_splits(D[dn], "T3", rep):
                    x = P[rep, wi, te]
                    sd = np.nanstd(x)
                    Pz[rep, te] = (x - np.nanmean(x)) / sd if len(te) > 1 and sd > 1e-12 else 0.0
            o1 = rwv(P[:, wi], rows, m, n_boot=N_BOOT2, two_way=True, seed=SEED + 11)
            o2 = rwv(Pz, rows, m, n_boot=N_BOOT2, two_way=True, seed=SEED + 11)
            bp.append({"dataset": dn, "features": f, "window": WINDOWS[wi], "r_pooled": o1["r"], "r_pooled_lo2": o1["r_lo"],
                       "r_pooled_hi2": o1["r_hi"], "r_block_standardised": o2["r"], "r_block_lo2": o2["r_lo"],
                       "r_block_hi2": o2["r_hi"]})
    out["pooling_sensitivity"] = pd.DataFrame(bp)

    # R12 CorrCA filters fitted without the test video vs filters fitted on all Exp 2 videos
    lv_ = []
    for f in ("All (Eye+EEG+HR)", "EEG", "EEG ISC C1 only"):
        rows = D["MM"].rows
        for s in ("T1", "T3"):
            ka, kb = ("MML", f, s, "ridge", "dg"), ("MM", f, s, "ridge", "dg")
            if ka not in PR or kb not in PR:
                continue
            for sub, msub in (("all videos", np.ones(len(rows), bool)),
                              ("videos shared with Exp 2", np.isin(rows["video"].values, LOVO_VIDEOS))):
                m = mask_for(kb) & msub
                for wi in (W15, W100):
                    o = rwv(PR[ka][:, wi], rows, m, PR[kb][:, wi], n_boot=N_BOOT2 if s == "T3" else N_BOOT,
                            two_way=s == "T3", seed=SEED + 11)
                    lv_.append({"features": f, "scheme": s, "rows": sub, "window": WINDOWS[wi],
                                "r_leave_video_out_filters": o["r"], "r_all_video_filters": o["r2"],
                                "delta_r": o["delta"], "delta_lo": o["d_lo"], "delta_hi": o["d_hi"]})
    out["corrca_filter_leakage"] = pd.DataFrame(lv_)

    # R10 analysis register
    out["analysis_register"] = pd.DataFrame(ANALYSIS_REGISTER, columns=["id", "analysis", "status", "reported_in"])

    for k, v in out.items():
        v.to_csv(os.path.join(TAB, k + ".csv"), index=False)
    return out


def new_methods_table(D, PR, ROCK, CNN, mask_for):
    """Each extended configuration vs the pre-specified ridge model of the same cohort on
    identical rows (paired learner and learner x video bootstrap; BH-FDR over the family)."""
    base = {"EYE": "Eye", "MM": "All (Eye+EEG+HR)"}
    cands = []
    for k in PR:
        dn, f, s, mdl, mode = k
        if s not in ("T1", "T3"):
            continue
        if (f in EXT_SETS[dn] and mdl in ("ridge", "gbm")) or (f, mode) == ("EEG Riemannian tangent space", "conv") \
                or (mdl in ("gp", "rank", "dro", "stack")):
            cands.append((k, PR[k]))
    for (dn, s), P in ROCK.items():
        cands.append(((dn, base[dn] if dn == "EYE" else "Eye+EEG sequences", s, "rocket", "dg"), P.transpose(0, 1, 2)))
    for (dn, s), P in CNN.items():
        cands.append(((dn, base[dn] if dn == "EYE" else "Eye+EEG sequences", s, "cnn", "dg"), P))
    rows_ = []
    for (dn, f, s, mdl, mode), P in cands:
        Pb = PR[(dn, base[dn], s, "ridge", "dg")]
        rows = D[dn].rows
        m = mask_for((dn, base[dn]))
        for wi in range(len(WINDOWS)):
            o = rwv(P[:, wi], rows, m, Pb[:, wi])
            o2 = rwv(P[:, wi], rows, m, Pb[:, wi], n_boot=N_BOOT2, two_way=True, seed=SEED + 11)
            rows_.append({"dataset": dn, "features": f, "model": mdl, "mode": mode, "scheme": s, "window": WINDOWS[wi],
                          "n_repeats": P.shape[0], "r": o["r"], "r_lo": o["r_lo"], "r_hi": o["r_hi"],
                          "r_lo2": o2["r_lo"], "r_hi2": o2["r_hi"], "r_baseline": o["r2"],
                          "delta_r": o["delta"], "delta_lo": o["d_lo"], "delta_hi": o["d_hi"],
                          "delta_lo2": o2["d_lo"], "delta_hi2": o2["d_hi"], "p_boot_two_sided": o["p_boot_two_sided"]})
    t = pd.DataFrame(rows_)
    t["q_fdr"] = stats.false_discovery_control(np.clip(t["p_boot_two_sided"].values, 1e-4, 1))
    t.to_csv(os.path.join(TAB, "new_methods_comparison.csv"), index=False)
    return t


# %% Simulation of validation leakage and interval coverage in crossed data
# Generative model (fully crossed; one row per learner x stimulus):
#   y_ls = a_s + beta x1_ls + u_l + c_s x2_ls + e_ls,   e ~ N(0, 1)
#   a_s  stimulus offset (irrelevant for the within-stimulus metric), N(0, 1)
#   x1   generalizable signal (same slope for every learner and stimulus)
#   u_l  learner-specific effect, N(0, sd_u^2), independent of all features
#   c_s  stimulus-specific slope of x2, N(0, sd_c^2)
# Features: x1, x2, a stable learner "fingerprint" f_l + noise (3 dims; e.g. baseline pupil
# size or blink rate; the noise SD sets how identifiable learners are) and stimulus
# descriptors h_s (2 dims; e.g. duration, luminance).  u_l and c_s are independent of f_l and
# h_s, so an algorithm can exploit them only by recognising learners or stimuli seen in
# training.  Estimand: within-stimulus r for NEW learners on NEW stimuli ("truth": the model
# fitted on the whole simulated sample, evaluated on 200 new learners x 20 new stimuli).
# For the joint hold-out, the learner bootstrap interval, the two-way (learner x stimulus)
# bootstrap interval and the random-effects prediction interval for a new stimulus are
# computed on the fixed out-of-fold predictions, exactly as in the empirical analysis.
LEAK_N_LEARNERS = 60
LEAK_BASE = {"n_stimuli": 10, "fp_noise": 0.3, "beta": 0.6, "sd_u": 1.0, "sd_c": 1.0}
LEAK_CONDITIONS = [  # (factor, level label, overrides, algorithms)
    ("source", "learner-specific effects", {"sd_c": 0.0}, ("gbm", "ridge")),
    ("source", "stimulus-specific effects", {"sd_u": 0.0}, ("gbm", "ridge")),
    ("source", "both", {}, ("gbm", "ridge")),
    ("n_stimuli", "5", {"n_stimuli": 5}, ("gbm",)),
    ("n_stimuli", "20", {"n_stimuli": 20}, ("gbm",)),
    ("n_stimuli", "40", {"n_stimuli": 40}, ("gbm",)),
    ("fp_noise", "0.1", {"fp_noise": 0.1}, ("gbm",)),
    ("fp_noise", "1", {"fp_noise": 1.0}, ("gbm",)),
    ("fp_noise", "3", {"fp_noise": 3.0}, ("gbm",)),
    ("beta", "0", {"beta": 0.0}, ("gbm",)),
    ("beta", "0.3", {"beta": 0.3}, ("gbm",)),
    ("beta", "1", {"beta": 1.0}, ("gbm",)),
]
LEAK_SCHEMES = {"random": "Random rows", "learner": "Learner-only hold-out",
                "stimulus": "Stimulus-only hold-out", "joint": "Learner x stimulus hold-out"}
N_LEAK_SIM = 10 if QUICK else 100
N_LEAK_BOOT = 50 if QUICK else 300


def _leak_make(rng, nL, nS, sd_u, sd_c, fp_noise, beta):
    f = rng.normal(size=(nL, 3))
    u = rng.normal(0, sd_u, nL)
    h = rng.normal(size=(nS, 2))
    c = rng.normal(0, sd_c, nS)
    a = rng.normal(0, 1, nS)
    L, S = np.repeat(np.arange(nL), nS), np.tile(np.arange(nS), nL)
    x1, x2 = rng.normal(size=len(L)), rng.normal(size=len(L))
    X = np.column_stack([x1, x2, f[L] + fp_noise * rng.normal(size=(len(L), 3)), h[S]])
    return X, a[S] + beta * x1 + u[L] + c[S] * x2 + rng.normal(size=len(L)), L, S


def _leak_fit(model, Xtr, ytr, Xte, seed):
    if model == "gbm":
        return HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
                                             min_samples_leaf=5, random_state=seed).fit(Xtr, ytr).predict(Xte)
    from sklearn.linear_model import Ridge
    mu, sd = Xtr.mean(0), Xtr.std(0)
    return Ridge(alpha=1.0).fit((Xtr - mu) / sd, ytr).predict((Xte - mu) / sd)


def _leak_one(seed, par, model):
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(seed)
    nL, nS = LEAK_N_LEARNERS, par["n_stimuli"]
    X, y, L, S = _leak_make(rng, nL, nS, par["sd_u"], par["sd_c"], par["fp_noise"], par["beta"])
    groups = [np.where(S == s)[0] for s in range(nS)]
    ones = np.ones((1, len(y)))
    out = {}
    # new population (same draws as before: generated from `rng` right after the study sample)
    Xn, yn, _, Sn = _leak_make(rng, 200, 20, par["sd_u"], par["sd_c"], par["fp_noise"], par["beta"])
    gn = [np.where(Sn == s)[0] for s in range(20)]
    fr_ = np.random.default_rng(seed + 1)
    fl = fr_.permutation(nL) % 5
    fs = fr_.permutation(nS) % min(5, nS)
    for sch in LEAK_SCHEMES:
        if sch == "random":
            f = fr_.permutation(len(y)) % 10
            folds = [(f != k, f == k) for k in range(10)]
        elif sch == "learner":
            folds = [(fl[L] != k, fl[L] == k) for k in range(5)]
        elif sch == "stimulus":
            folds = [(fs[S] != k, fs[S] == k) for k in range(fs.max() + 1)]
        else:
            folds = [((fs[S] != j) & (fl[L] != k), (fs[S] == j) & (fl[L] == k)) for j in range(fs.max() + 1)
                     for k in range(5)]
        P = np.full(len(y), np.nan)
        z_fold = []                       # accuracy of each fold-sized model in the new population
        for tr, te in folds:
            ytr = zscore_cells(y, S, np.where(tr)[0])          # training rows only, within stimulus
            if sch == "joint":
                pr_ = _leak_fit(model, X[tr], ytr[tr], np.vstack([X[te], Xn]), seed)
                P[te] = pr_[:te.sum()]
                pn_k = pr_[te.sum():]
                z_fold.append([np.arctanh(np.clip(np.corrcoef(pn_k[g_], yn[g_])[0, 1], -.999, .999)) for g_ in gn])
            else:
                P[te] = _leak_fit(model, X[tr], ytr[tr], X[te], seed)
        out[sch] = float(wcell_r_batch(ones, P[None], y, groups)[0, 0])
        if sch == "joint":
            zf = np.array(z_fold)                          # folds x new stimuli
            out["truth_fold"] = float(np.tanh(zf.mean()))
            rn_fold = np.tanh(zf.mean(0))
        if sch == "joint":
            br = np.random.default_rng(seed + 2)
            cl = np.stack([np.bincount(br.integers(0, nL, nL), minlength=nL) for _ in range(N_LEAK_BOOT)])
            cs = np.stack([np.bincount(br.integers(0, nS, nS), minlength=nS) for _ in range(N_LEAK_BOOT)])
            bl = wcell_r_batch(cl[:, L].astype(float), P[None], y, groups)[:, 0]
            b2 = wcell_r_batch((cl[:, L] * cs[:, S]).astype(float), P[None], y, groups)[:, 0]
            out["ci_learner"] = tuple(np.nanpercentile(bl, [2.5, 97.5]))
            out["ci_two_way"] = tuple(np.nanpercentile(b2, [2.5, 97.5]))
            zs = np.array([np.arctanh(np.clip(np.corrcoef(P[g_], y[g_])[0, 1], -.999, .999)) for g_ in groups])
            meta = reml_meta(zs, np.full(nS, 1 / (nL - 3)))
            out["pi"] = (meta["pi_lo"], meta["pi_hi"])
    pn = _leak_fit(model, X, zscore_cells(y, S), Xn, seed)
    out["truth"] = float(wcell_r_batch(np.ones((1, len(yn))), pn[None], yn, gn)[0, 0])
    rn = np.array([np.corrcoef(pn[g_], yn[g_])[0, 1] for g_ in gn])
    out["pi_cover"] = float(np.mean((rn >= out["pi"][0]) & (rn <= out["pi"][1])))
    out["pi_cover_fold"] = float(np.mean((rn_fold >= out["pi"][0]) & (rn_fold <= out["pi"][1])))
    return out


def run_leakage_simulation():
    """Bias of four validation schemes against the true accuracy for new learners on new
    stimuli, across design factors, and coverage of the intervals used in this study."""
    sfile = os.path.join(CACHE_M, "leakage_simulation_design_v2.pkl")
    if os.path.exists(sfile) and not FORCE:
        with open(sfile, "rb") as fh:
            sim = pickle.load(fh)
    else:
        log(f"Section 17: leakage simulation ({len(LEAK_CONDITIONS)} conditions)")
        jobs = []
        for i, (fac, lev, ov, algs) in enumerate(LEAK_CONDITIONS):
            nrep = N_LEAK_SIM // 2 if ov.get("n_stimuli", 0) >= 40 else N_LEAK_SIM
            for mdl in algs:
                jobs += [(fac, lev, {**LEAK_BASE, **ov}, mdl, SEED + 10000 * i + j) for j in range(nrep)]
        jobs.sort(key=lambda j: -j[2]["n_stimuli"])                  # largest designs first
        outs = Parallel(n_jobs=N_JOBS)(delayed(_leak_one)(sd, par, mdl) for _, _, par, mdl, sd in jobs)
        rows_ = []
        for (fac, lev, par, mdl, sd), o in zip(jobs, outs):
            rows_.append({"factor": fac, "level": lev, "algorithm": mdl, "replication": sd, **par,
                          **{k: o[k] for k in list(LEAK_SCHEMES) + ["truth", "truth_fold", "pi_cover", "pi_cover_fold"]},
                          "ci_learner_lo": o["ci_learner"][0], "ci_learner_hi": o["ci_learner"][1],
                          "ci_two_way_lo": o["ci_two_way"][0], "ci_two_way_hi": o["ci_two_way"][1],
                          "pi_lo": o["pi"][0], "pi_hi": o["pi"][1]})
        sim = pd.DataFrame(rows_)
        with open(sfile, "wb") as fh:
            pickle.dump(sim, fh)
    summ, cov = [], []
    for (fac, lev, mdl), g in sim.groupby(["factor", "level", "algorithm"], sort=False):
        for sch, lab in LEAK_SCHEMES.items():
            d = g[sch] - g["truth"]
            se = d.std(ddof=1) / np.sqrt(len(d))
            summ.append({"factor": fac, "level": lev, "algorithm": mdl, "scheme": lab, "n_replications": len(d),
                         "mean_estimate": g[sch].mean(), "mean_truth": g["truth"].mean(),
                         "mean_bias": d.mean(), "bias_lo": d.mean() - 1.96 * se, "bias_hi": d.mean() + 1.96 * se,
                         "sd_estimate": g[sch].std(ddof=1)})
        cov.append({"factor": fac, "level": lev, "algorithm": mdl, "n_replications": len(g),
                    "coverage_learner_ci": float(((g["ci_learner_lo"] <= g["truth"]) & (g["truth"] <= g["ci_learner_hi"])).mean()),
                    "coverage_two_way_ci": float(((g["ci_two_way_lo"] <= g["truth"]) & (g["truth"] <= g["ci_two_way_hi"])).mean()),
                    "coverage_prediction_interval": float(g["pi_cover"].mean()),
                    "mean_truth": float(g["truth"].mean()), "mean_truth_fold_models": float(g["truth_fold"].mean()),
                    "coverage_learner_ci_fold": float(((g["ci_learner_lo"] <= g["truth_fold"]) & (g["truth_fold"] <= g["ci_learner_hi"])).mean()),
                    "coverage_two_way_ci_fold": float(((g["ci_two_way_lo"] <= g["truth_fold"]) & (g["truth_fold"] <= g["ci_two_way_hi"])).mean()),
                    "coverage_prediction_interval_fold": float(g["pi_cover_fold"].mean()),
                    "width_learner_ci": float((g["ci_learner_hi"] - g["ci_learner_lo"]).mean()),
                    "width_two_way_ci": float((g["ci_two_way_hi"] - g["ci_two_way_lo"]).mean())})
    out = {"leakage_simulation": sim, "leakage_simulation_summary": pd.DataFrame(summ),
           "leakage_simulation_coverage": pd.DataFrame(cov)}
    for k, v in out.items():
        v.to_csv(os.path.join(TAB, k + ".csv"), index=False)
    return out


# %% Main
def fr2(v, digits=2, lead=False):
    """APA-style number: .12, -.05 (no leading zero) unless lead=True."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "NA"
    s = f"{v:.{digits}f}"
    s = s.lstrip("-") if float(s) == 0 else s          # no "-.00" for values that round to zero
    if not lead:
        s = s.replace("0.", ".", 1) if s.startswith(("0.", "-0.")) else s
    return s.replace("-", "−")


def fp(p):
    if p is None or np.isnan(p):
        return "NA"
    if p < 0.001:
        return "< .001"
    return "= " + fr2(p, 3)


def num_apa(v, digits=2):
    """APA number style: no leading zero, true minus sign."""
    t = f"{v:.{digits}f}"
    t = t.lstrip("-") if float(t) == 0 else t
    t = t.replace("0.", ".", 1) if t.startswith(("0.", "-0.")) else t
    return t.replace("-", "−")


def p_apa(v, permutation=False):
    """p values: '.001' for the smallest attainable permutation p, '< .001' otherwise."""
    if v is None or not np.isfinite(v):
        return "—"
    if permutation and v <= 1 / (N_PERM + 1) + 1e-9:
        return ".001"
    return "< .001" if v < 0.001 else num_apa(v, 3)


# labels of coded values in the formatted tables
VALUE_LABELS = {
    "dataset": {"EYE": "Eye", "MM": "Multimodal", "MML": "Multimodal"},
    "scheme": {"naive": "Random rows", "T1": "New learners", "T2": "New videos", "T3": "New learners + videos",
               "T4": "New cohort", "T5": "Exp 5 (condition shift)", "H1": "Validation subset",
               "H3": "Validation subset, new video"},
    "model": MODEL_LABEL, "algorithm": {"gbm": "Gradient boosting", "ridge": "Ridge"},
    "mode": {"dg": "stimulus-referenced", "conv": "conventional"},
    "reference": {"cell": "same cohort (adaptive)", "other_cohort": "training cohorts"},
    "factor": {"source": "source of dependence", "n_stimuli": "number of stimuli",
               "fp_noise": "fingerprint noise SD", "beta": "signal slope"},
    "level": {"both": "both sources (baseline)", "learner-specific effects": "learner effects only",
              "stimulus-specific effects": "stimulus effects only"},
    "window": {"15s": "15 s"}, "Window": {"15s": "15 s"},
    "predictor": {"isc_gaze": "Gaze ISC", "isc_pupil": "Pupil ISC", "gaze_dist": "Gaze distance",
                  "isc_eeg1": "EEG ISC, component 1", "isc_eeg2": "EEG ISC, component 2",
                  "isc_eeg3": "EEG ISC, component 3", "isc_hr": "Heart-rate ISC",
                  "OOF prediction (eye)": "Out-of-fold prediction (eye model)",
                  "OOF prediction (all modalities)": "Out-of-fold prediction (all-modality model)"},
    "features": {"All (Eye+EEG+HR)": "Eye + EEG + HR", "EEG ISC C1 only": "EEG ISC, component 1 only"},
}


def main():
    open(LOG_PATH, "w").close()
    t0 = time.time()
    S = {"versions": {"python": platform.python_version(), "numpy": np.__version__,
                      "scipy": __import__("scipy").__version__, "pandas": pd.__version__,
                      "sklearn": sklearn.__version__, "statsmodels": statsmodels.__version__,
                      "matplotlib": matplotlib.__version__, "torch": __import__("torch").__version__},
         "config": {"SEED": SEED, "N_REP_T1": N_REP_T1, "N_REP_T3": N_REP_T3, "N_PERM": N_PERM,
                    "N_BOOT": N_BOOT, "N_BOOT2": N_BOOT2, "NI_MARGIN": NI_MARGIN,
                    "HOLDOUT_FRAC": HOLDOUT_FRAC, "QUICK": QUICK}, "prespecified": PRESPECIFIED}
    VAL = {}
    log("versions", S["versions"])

    # Outcome audit, CorrCA, validity, features
    rel, al, ver = run_outcome_audit()
    sca = scoring_audit()
    scores = pd.concat([load_scores(e) for e in LABELLED_EXPS], ignore_index=True)
    traits = load_traits()
    W, A, gamma = run_corrca()
    S["corrca_gamma"] = gamma
    val = run_validity(W)
    vdata = run_extraction(W, scores)
    riem = run_riemann(vdata)
    holdout = assign_holdout(scores)
    full = {"MM": Dataset("MM", vdata, scores, traits, holdout, ("eye", "eeg", "hr"), riem=riem),
            "EYE": Dataset("EYE", vdata, scores, traits, holdout, ("eye",))}
    D = {k: v.light() for k, v in full.items()}
    SALB = saliency_synchrony(D)                        # exploratory (A22); None without saliency traces
    tl = D["EYE"].F[W100][:, RAW_IDX["track_loss"]]
    tl_mm = D["MM"].F[W100][:, RAW_IDX["track_loss"]]

    desc = []
    for k, ds in D.items():
        for role, g in ds.rows.groupby("role"):
            desc.append({"dataset": k, "role": role,
                         "experiments": ",".join(map(str, sorted(g["exp"].unique()))),
                         "learners": g["pid"].nunique(), "recordings": len(g),
                         "videos": g["video"].nunique(), "cells": g["cell"].nunique()})
    desc = pd.DataFrame(desc)
    desc.to_csv(os.path.join(TAB, "datasets.csv"), index=False)
    ov = []
    for e in (1, 3, 4):
        ge = D["EYE"].rows[(D["EYE"].rows["exp"] == e) & (D["EYE"].rows["role"] == "dev")]
        gm = D["MM"].rows[(D["MM"].rows["exp"] == e) & (D["MM"].rows["role"] == "dev")]
        ov.append({"exp": e, "eye_learners": ge["pid"].nunique(), "eye_videos": ge["video"].nunique(),
                   "mm_learners": gm["pid"].nunique(), "mm_videos": gm["video"].nunique()})
    pd.DataFrame(ov).to_csv(os.path.join(TAB, "experiments_overview.csv"), index=False)
    # multimodal set with CorrCA filters fitted without each test video (filter-leakage check)
    vdata_l, lovo_videos = corrca_lovo_vdata(vdata, W, gamma)
    S["corrca_lovo_videos"] = lovo_videos
    global LOVO_VIDEOS
    LOVO_VIDEOS = lovo_videos
    D["MML"] = Dataset("MM", vdata_l, scores, traits, holdout, ("eye", "eeg", "hr"), riem=riem).light()
    del vdata_l
    log(desc.to_string())
    dq = []
    for c in vdata["cells"]:
        sc = scores[(scores["exp"] == c["exp"]) & (scores["stim"] == c["stim"])]
        dq.append({"cell": f"E{c['exp']}-{c['video']}", "scored": len(sc),
                   "with_eye": int(c["has_eye"].sum()), "with_eeg": int(c["has_eeg"].sum()),
                   "with_valid_hr": int(c["has_hr"].sum()), "duration_s": c["nb"] * BIN_S})
    pd.DataFrame(dq).to_csv(os.path.join(TAB, "audit_data_availability.csv"), index=False)
    S["track_loss_100"] = {"median": float(np.nanmedian(tl)), "p90": float(np.nanpercentile(tl, 90)),
                           "n_gt_0p5_all_roles": int(np.sum(tl > 0.5)),
                           "n_gt_0p5_dev": int(np.sum((tl > 0.5) & (D["EYE"].rows["role"] == "dev").values))}
    secs = pd.DataFrame([{"video": v, "dur_s": d["nb"] * BIN_S,
                          **{w: k * BIN_S for w, k in zip(WINDOWS, d["k"])}}
                         for v, d in D["EYE"].videos.items()])
    secs.to_csv(os.path.join(TAB, "observed_seconds_per_window.csv"), index=False)

    # Repeated-CV configurations (development learners only)
    res_file = os.path.join(CACHE_M, "predictions.pkl")
    PR = {}
    if os.path.exists(res_file) and not FORCE:
        with open(res_file, "rb") as fh:
            PR = pickle.load(fh)
        PR = {(k[0], FEATURE_SET_ALIASES.get(k[1], k[1])) + tuple(k[2:]): v for k, v in PR.items()}
    tasks = []

    def add(key, dname, **kw):
        if key not in PR:
            tasks.append((key, dname, kw))

    FS_MM = {"Eye": EYE_ALL, "EEG": EEG_ALL, "HR": HR_ALL, "Eye+EEG": EYE_ALL + EEG_ALL,
             "Eye+HR": EYE_ALL + HR_ALL, "EEG+HR": EEG_ALL + HR_ALL,
             "All (Eye+EEG+HR)": EYE_ALL + EEG_ALL + HR_ALL, "Synchrony only": ALL_SYNC}
    ALLF = FS_MM["All (Eye+EEG+HR)"]
    for s in SCHEMES:
        add(("EYE", "Eye", s, "ridge", "dg"), "EYE", feats=EYE_ALL, scheme=s)
        add(("EYE", "Eye", s, "ridge", "conv"), "EYE", feats=EYE_ALL, scheme=s, mode="conv")
        for f in ("Eye", "EEG", "HR", "All (Eye+EEG+HR)", "Synchrony only"):
            add(("MM", f, s, "ridge", "dg"), "MM", feats=FS_MM[f], scheme=s)
        add(("MM", "All (Eye+EEG+HR)", s, "ridge", "conv"), "MM", feats=ALLF, scheme=s, mode="conv")
    for f in ("Eye+EEG", "Eye+HR", "EEG+HR"):
        for s in ("T1", "T3"):
            add(("MM", f, s, "ridge", "dg"), "MM", feats=FS_MM[f], scheme=s)
    for s in ("T1", "T3"):
        add(("EYE", "Eye", s, "gbm", "dg"), "EYE", feats=EYE_ALL, scheme=s, model="gbm")
        add(("MM", "All (Eye+EEG+HR)", s, "gbm", "dg"), "MM", feats=ALLF, scheme=s, model="gbm")
    # baselines on identical rows and splits
    for dn, feats, trs in (("EYE", EYE_ALL, TRAITS_EYE), ("MM", ALLF, TRAITS_MM)):
        ds = D[dn]
        for s in ("T1", "T3"):
            add((dn, "Null (training cell mean)", s, "null", "dg"), dn, feats=[], scheme=s, model="null")
            add((dn, "Pre-session characteristics", s, "ridge", "dg"), dn, feats=trs, scheme=s)
            add((dn, "Pre-session characteristics + current physiology", s, "ridge", "dg"), dn,
                feats=trs + feats, scheme=s)
            add((dn, "Reference-free eye (no other viewers)", s, "ridge", "conv"), dn,
                feats=EYE_REFFREE, scheme=s, mode="conv")
            add((dn, "Gaze ISC only", s, "ridge", "dg"), dn, feats=["isc_gaze"], scheme=s)
            add((dn, "Retrospective profile: other-video scores", s, "ridge", "dg"), dn, feats=[],
                scheme=s, extra=make_extra(ds, "hist"))
            add((dn, "Retrospective profile: other-video scores + current physiology", s, "ridge", "dg"),
                dn, feats=feats, scheme=s, extra=make_extra(ds, "hist cur"))
            add((dn, "Retrospective profile: other-video physiology", s, "ridge", "dg"), dn, feats=[],
                scheme=s, extra=make_extra(ds, "prof", feats))
            add((dn, "Retrospective profile: other-video physiology + current physiology", s, "ridge", "dg"),
                dn, feats=feats, scheme=s, extra=make_extra(ds, "prof cur", feats))
        if dn == "MM":
            for s in ("T1", "T3"):
                add((dn, "Conventional EEG band power (no other viewers)", s, "ridge", "conv"), dn,
                    feats=EEG_SPEC, scheme=s, mode="conv")
                add((dn, "EEG ISC C1 only", s, "ridge", "dg"), dn, feats=["isc_eeg1"], scheme=s)
                add((dn, "Heart-rate ISC only", s, "ridge", "dg"), dn, feats=["isc_hr"], scheme=s)
    GROUPS = {"Gaze synchrony": EYE_SYNC, "Pupil": EYE_PUPIL, "Oculomotor": EYE_OCULO,
              "EEG synchrony": EEG_SYNC, "EEG spectral": EEG_SPEC, "HR level/variability": HR_RAW,
              "HR synchrony": ["isc_hr"]}
    for g, fts in GROUPS.items():
        for s in ("T1", "T3"):
            add(("MM", g, s, "ridge", "dg"), "MM", feats=fts, scheme=s)
    for s in ("T1", "T3"):
        add(("MM", "Synchrony + EEG spectral", s, "ridge", "dg"), "MM", feats=ALL_SYNC + EEG_SPEC, scheme=s)
    for m in (2, 5, 10, 20):
        add(("EYE", f"Eye, {m} reference viewers", "T3", "ridge", "dg"), "EYE", feats=EYE_ALL,
            scheme="T3", ref_size=m)
        add(("MM", f"All, {m} reference viewers", "T3", "ridge", "dg"), "MM", feats=ALLF,
            scheme="T3", ref_size=m)
    add(("MM", "Reference-free physiology (no other viewers)", "T3", "ridge", "conv"), "MM",
        feats=EYE_REFFREE + EEG_SPEC + HR_RAW, scheme="T3", mode="conv")
    # sensitivity analyses: models re-fitted without the excluded recordings
    for s in ("T1", "T3"):
        add(("EYE", "Eye [excl. Exp 1]", s, "ridge", "dg"), "EYE", feats=EYE_ALL, scheme=s,
            rows_mask=eval_mask(D["EYE"], "[excl. Exp 1]"))
        add(("EYE", "Eye [excl. track loss > 50%]", s, "ridge", "dg"), "EYE", feats=EYE_ALL, scheme=s,
            rows_mask=eval_mask(D["EYE"], "[excl. track loss > 50%]", tl))
        add(("MM", "All (Eye+EEG+HR) [excl. track loss > 50%]", s, "ridge", "dg"), "MM", feats=ALLF,
            scheme=s, rows_mask=eval_mask(D["MM"], "[excl. track loss > 50%]", tl_mm))
    # Exploratory: reference viewers.  The two roles of the reference group are varied
    # separately: synchrony computed against N viewers (normalisation against all available
    # viewers) and per-video normalisation estimated from N viewers (synchrony against all).
    for m in REF_SIZES:
        for mode_, tag_ in (("sync", "synchrony only"), ("norm", "normalization only")):
            add(("EYE", f"Eye, {m} reference viewers [{tag_}]", "T3", "ridge", "dg"), "EYE", feats=EYE_ALL,
                scheme="T3", ref_size=m, ref_mode=mode_)
            add(("MM", f"All, {m} reference viewers [{tag_}]", "T3", "ridge", "dg"), "MM", feats=ALLF,
                scheme="T3", ref_size=m, ref_mode=mode_)
    # CorrCA filters fitted without the test video (sensitivity analysis for filter leakage)
    for f, fts in (("All (Eye+EEG+HR)", ALLF), ("EEG", EEG_ALL), ("EEG ISC C1 only", ["isc_eeg1"])):
        for s in ("T1", "T3"):
            add(("MML", f, s, "ridge", "dg"), "MML", feats=fts, scheme=s)
    for m in (1, 3, 8, 15):
        add(("EYE", f"Eye, {m} reference viewers", "T3", "ridge", "dg"), "EYE", feats=EYE_ALL,
            scheme="T3", ref_size=m)
        add(("MM", f"All, {m} reference viewers", "T3", "ridge", "dg"), "MM", feats=ALLF,
            scheme="T3", ref_size=m)
    add(("EYE", "Eye, archived references (other cohorts)", "T3", "ridge", "dg"), "EYE", feats=EYE_ALL,
        scheme="T3", policy="other_cohort")
    add(("MM", "All, archived references (other cohorts)", "T3", "ridge", "dg"), "MM", feats=ALLF,
        scheme="T3", policy="other_cohort")
    # Exploratory (A22, A23): reference-free alternatives to the reference viewers.  Added after
    # the primary analyses; each specified before it was run and run once under joint hold-out
    # (new learners + new videos).  Neither uses other viewers: global scaling on training rows.
    for dn, stem, fts in (("EYE", "Reference-free eye", EYE_REFFREE),
                          ("MM", "Reference-free physiology", EYE_REFFREE + EEG_SPEC + HR_RAW)):
        add((dn, f"{stem}, self-referenced", "T3", "ridge", "self"), dn, feats=fts, scheme="T3", mode="self")
        if SALB is not None:
            add((dn, f"{stem} + saliency synchrony", "T3", "ridge", "conv"), dn, feats=fts + ["isc_sal"],
                scheme="T3", mode="conv")
            # sensitivity analysis (labelled as such): without the Enzyme video, refitted
            ref0 = "Reference-free eye (no other viewers)" if dn == "EYE" else "Reference-free physiology (no other viewers)"
            add((dn, f"{stem} + saliency synchrony [excl. Enzyme]", "T3", "ridge", "conv"), dn,
                feats=fts + ["isc_sal"], scheme="T3", mode="conv", rows_mask=eval_mask(D[dn], "[excl. Enzyme]"))
            add((dn, f"{ref0} [excl. Enzyme]", "T3", "ridge", "conv"), dn, feats=fts, scheme="T3", mode="conv",
                rows_mask=eval_mask(D[dn], "[excl. Enzyme]"))
    # Exp 1 only: pre-video domain-knowledge test (available before viewing)
    m_e1 = eval_mask(D["EYE"], "E1:")
    add(("EYE", "E1: pre-video domain test", "T1", "ridge", "dg"), "EYE", feats=["domain"], scheme="T1",
        rows_mask=m_e1)
    add(("EYE", "E1: eye", "T1", "ridge", "dg"), "EYE", feats=EYE_ALL, scheme="T1", rows_mask=m_e1)
    add(("EYE", "E1: domain test + current eye", "T1", "ridge", "dg"), "EYE", feats=["domain"] + EYE_ALL,
        scheme="T1", rows_mask=m_e1)
    if tasks:
        log(f"Section 11: {len(tasks)} repeated-CV configurations")
        jobs = [(t, rp) for t in tasks for rp in range(n_rep_for(t[2]["scheme"], t[2].get("model", "ridge")))]
        # slow learners first for load balancing
        jobs.sort(key=lambda j: -{"stack": 50, "gp": 8, "rank": 4}.get(j[0][2].get("model", "ridge"), 1)
                  * (6 if j[0][2]["scheme"] == "T3" else 1))
        out = Parallel(n_jobs=N_JOBS)(delayed(run_config)(D[t[1]], **t[2], reps=[rp]) for t, rp in jobs)
        got = {}
        for (t, rp), o in zip(jobs, out):
            got.setdefault(t[0], {})[rp] = o[0]
        PR.update({k: np.stack([v[i] for i in sorted(v)]) for k, v in got.items()})
        with open(res_file, "wb") as fh:
            pickle.dump(PR, fh, protocol=4)
    if ("MM", "Synchrony + permuted EEG spectral", "T1", "ridge", "dg") not in PR:
        dsn = Dataset.__new__(Dataset)
        dsn.__dict__.update(D["MM"].__dict__)
        dsn.F = D["MM"].F.copy()
        rng = np.random.default_rng(SEED + 3)
        for c in np.unique(dsn.rows["cell"]):
            m = np.where(dsn.rows["cell"] == c)[0]
            perm = rng.permutation(m)
            for f in EEG_SPEC:
                dsn.F[:, m, RAW_IDX[f]] = D["MM"].F[:, perm, RAW_IDX[f]]
        for s in ("T1", "T3"):
            PR[("MM", "Synchrony + permuted EEG spectral", s, "ridge", "dg")] = run_config(
                dsn, ALL_SYNC + EEG_SPEC, s)
        with open(res_file, "wb") as fh:
            pickle.dump(PR, fh, protocol=4)

    def mask_for(key):
        dn, fname = key[0], key[1]
        return eval_mask(D[dn], fname, tl if dn == "EYE" else tl_mm)

    # Summarise repeated CV (within-cell r; development learners)
    log("Summarising repeated-CV results")
    summ = []
    for key, P in PR.items():
        dn, fname, scheme, model, mode = key
        rows = D[dn].rows
        m = mask_for(key)
        for wi, w in enumerate(WINDOWS):
            Pw = P[:, wi]
            if np.isnan(Pw[:, m]).all():
                continue
            summ.append(dict(dataset=dn, features=fname, scheme=scheme, model=model, mode=mode,
                             window=w, **summarize(Pw, rows, m, two_way=scheme in ("T2", "T3"))))
    res = pd.DataFrame(summ)
    res.to_csv(os.path.join(TAB, "results_repeated_cv.csv"), index=False)

    def R(dn, f, s, w, model="ridge", mode="dg", col="r"):
        g = res[(res["dataset"] == dn) & (res["features"] == f) & (res["scheme"] == s)
                & (res["window"] == w) & (res["model"] == model) & (res["mode"] == mode)]
        return g[col].iloc[0] if len(g) else np.nan

    sv = res[(res["model"] == "ridge") & res["scheme"].isin(["T1", "T3"])
             & ~res["features"].isin(REFFREE_ALT)].copy()
    sv["range"] = sv["r_max_repeats"] - sv["r_min_repeats"]
    sv["ci_width"] = sv["r_hi"] - sv["r_lo"]
    splitvar = sv.groupby("scheme").agg(n_configs=("r", "size"), median_sd_over_repeats=("r_sd_repeats", "median"),
                                        median_range_over_repeats=("range", "median"),
                                        max_range_over_repeats=("range", "max"),
                                        median_ci95_width=("ci_width", "median")).reset_index()
    splitvar.to_csv(os.path.join(TAB, "split_variability.csv"), index=False)

    # Paired comparisons on identical rows and splits
    COMPS = [
        # deployable incremental value (information available before/at prediction time)
        ("EYE", "Pre-session characteristics + current physiology", "Pre-session characteristics", "T1", "deployable"),
        ("EYE", "Pre-session characteristics + current physiology", "Pre-session characteristics", "T3", "deployable"),
        ("MM", "Pre-session characteristics + current physiology", "Pre-session characteristics", "T1", "deployable"),
        ("MM", "Pre-session characteristics + current physiology", "Pre-session characteristics", "T3", "deployable"),
        ("EYE", "E1: domain test + current eye", "E1: pre-video domain test", "T1", "deployable"),
        ("EYE", "E1: eye", "E1: pre-video domain test", "T1", "deployable"),
        ("EYE", "Eye", "Reference-free eye (no other viewers)", "T3", "reference dependence"),
        ("MM", "All (Eye+EEG+HR)", "Reference-free physiology (no other viewers)", "T3", "reference dependence"),
        # retrospective decomposition (not deployable; presentation order unknown)
        ("EYE", "Retrospective profile: other-video scores + current physiology",
         "Retrospective profile: other-video scores", "T1", "retrospective"),
        ("EYE", "Retrospective profile: other-video scores + current physiology",
         "Retrospective profile: other-video scores", "T3", "retrospective"),
        ("MM", "Retrospective profile: other-video scores + current physiology",
         "Retrospective profile: other-video scores", "T1", "retrospective"),
        ("MM", "Retrospective profile: other-video scores + current physiology",
         "Retrospective profile: other-video scores", "T3", "retrospective"),
        ("EYE", "Retrospective profile: other-video physiology + current physiology",
         "Retrospective profile: other-video physiology", "T1", "retrospective"),
        ("MM", "Retrospective profile: other-video physiology + current physiology",
         "Retrospective profile: other-video physiology", "T1", "retrospective"),
        ("EYE", "Eye", "Retrospective profile: other-video physiology", "T1", "retrospective"),
        ("MM", "All (Eye+EEG+HR)", "Retrospective profile: other-video physiology", "T1", "retrospective"),
        # modality / feature-set comparisons (matched multimodal sample)
        ("MM", "All (Eye+EEG+HR)", "Eye", "T1", "modality"), ("MM", "All (Eye+EEG+HR)", "Eye", "T3", "modality"),
        ("MM", "EEG", "Eye", "T3", "modality"),
        ("MM", "Synchrony only", "All (Eye+EEG+HR)", "T1", "modality"),
        ("MM", "Synchrony only", "All (Eye+EEG+HR)", "T3", "modality"),
        ("MM", "Synchrony + EEG spectral", "Synchrony only", "T1", "modality"),
        ("MM", "Synchrony + permuted EEG spectral", "Synchrony only", "T1", "modality"),
        ("EYE", "Eye", "Eye", "T3", "stimulus-referenced vs conventional"),
        ("MM", "All (Eye+EEG+HR)", "All (Eye+EEG+HR)", "T3", "stimulus-referenced vs conventional"),
    ]
    comps = []
    for dn, a, b, s, fam in COMPS:
        ka = (dn, a, s, "ridge", "dg")
        kb = (dn, b, s, "ridge", "conv" if (a == b or "Reference-free" in b) else "dg")
        if ka not in PR or kb not in PR:
            continue
        m = mask_for(ka) & mask_for(kb)
        for wi in (W15, W100):
            Pa, Pb = PR[ka][:, wi], PR[kb][:, wi]
            n = min(len(Pa), len(Pb))
            o = rwv(Pa[:n], D[dn].rows, m, Pb[:n])
            o2 = (rwv(Pa[:n], D[dn].rows, m, Pb[:n], n_boot=N_BOOT2, two_way=True, seed=SEED + 11)
                  if s in ("T2", "T3") else {"d_lo": np.nan, "d_hi": np.nan, "p_boot_two_sided": np.nan})
            comps.append({"family": fam, "dataset": dn, "model_a": a, "model_b": b + (" (conventional)" if a == b else ""),
                          "scheme": s, "window": WINDOWS[wi], "r_a": o["r"], "r_b": o["r2"], "delta_r": o["delta"],
                          "lo95": o["d_lo"], "hi95": o["d_hi"], "lo95_2": o2["d_lo"], "hi95_2": o2["d_hi"],
                          "p_boot_two_sided": o["p_boot_two_sided"], "p_boot_two_way": o2["p_boot_two_sided"]})
    comps = pd.DataFrame(comps)
    comps["q_fdr"] = stats.false_discovery_control(np.clip(comps["p_boot_two_sided"].values, 1e-4, 1))
    tw_ = comps["p_boot_two_way"].notna()
    comps.loc[tw_, "q_fdr_two_way"] = stats.false_discovery_control(
        np.clip(comps.loc[tw_, "p_boot_two_way"].values, 1e-3, 1))
    comps.to_csv(os.path.join(TAB, "paired_comparisons.csv"), index=False)

    # exploratory (A22, A23): reference-free alternatives vs reference-free features (own family,
    # own Benjamini-Hochberg control, so the comparisons above are unchanged)
    alt = []
    for dn, stem, fb, ff in (("EYE", "Reference-free eye", "Reference-free eye (no other viewers)", "Eye"),
                             ("MM", "Reference-free physiology", "Reference-free physiology (no other viewers)",
                              "All (Eye+EEG+HR)")):
        kb = (dn, fb, "T3", "ridge", "conv")
        for a, md, b_ in ((f"{stem} + saliency synchrony", "conv", fb), (f"{stem}, self-referenced", "self", fb),
                          (f"{stem} + saliency synchrony [excl. Enzyme]", "conv", f"{fb} [excl. Enzyme]")):
            ka, kb = (dn, a, "T3", "ridge", md), (dn, b_, "T3", "ridge", "conv")
            if ka not in PR or kb not in PR:
                continue
            m = mask_for(ka) & mask_for(kb)
            for wi in (W15, W100):
                Pa, Pb = PR[ka][:, wi], PR[kb][:, wi]
                n = min(len(Pa), len(Pb))
                o2 = rwv(Pa[:n], D[dn].rows, m, Pb[:n], n_boot=N_BOOT2, two_way=True, seed=SEED + 11)
                alt.append({"dataset": dn, "model_a": a, "model_b": b_, "window": WINDOWS[wi],
                            "sensitivity": "[excl. Enzyme]" in a,
                            "r_a": o2["r"], "r_b": o2["r2"], "delta_r": o2["delta"], "lo95_2": o2["d_lo"],
                            "hi95_2": o2["d_hi"], "p_boot_two_way": o2["p_boot_two_sided"],
                            "r_reference_based": np.nan if "Enzyme" in a else R(dn, ff, "T3", WINDOWS[wi])})
    alt = pd.DataFrame(alt)
    if len(alt):
        fam_ = ~alt["sensitivity"]
        alt.loc[fam_, "q_fdr_two_way"] = stats.false_discovery_control(
            np.clip(alt.loc[fam_, "p_boot_two_way"].values, 1e-3, 1))
        alt["share_of_gap_recovered"] = (alt["r_a"] - alt["r_b"]) / (alt["r_reference_based"] - alt["r_b"])
    alt.to_csv(os.path.join(TAB, "reference_free_alternatives.csv"), index=False)

    # Absolute-score estimand (separate; never mixed with relative results)
    ab = []
    for dn, f in (("EYE", "Eye"), ("MM", "All (Eye+EEG+HR)")):
        for s in ("T1", "T3"):
            P = PR[(dn, f, s, "ridge", "dg")]
            for wi in (W15, W100):
                ab.append({"dataset": dn, "features": f, "scheme": s, "window": WINDOWS[wi],
                           **abs_analysis(D[dn], P[:, wi], s)})
    ab = pd.DataFrame(ab)
    ab.to_csv(os.path.join(TAB, "absolute_score_estimand.csv"), index=False)

    # Primary family: permutation of the reported statistic + Holm
    pfile = os.path.join(TAB, "primary_permutation_tests.csv")
    if os.path.exists(pfile) and not FORCE:
        prim = pd.read_csv(pfile)
    else:
        log("Primary family: learner-level permutation tests (all CV repeats)")
        rows_ = []
        for hid, dn, fname, feats in (("P1/P2", "EYE", "Eye", EYE_ALL),
                                      ("P3/P4", "MM", "All (Eye+EEG+HR)", ALLF)):
            obs, p, null = permutation_test(D[dn], feats, "T3", [W15, W100])
            for j, wi in enumerate([W15, W100]):
                rows_.append({"hypothesis": hid.split("/")[j], "dataset": dn, "features": fname,
                              "scheme": "T3", "window": WINDOWS[wi], "r_reported": R(dn, fname, "T3", WINDOWS[wi]),
                              "r_permutation_statistic": obs[j], "p_perm_one_sided": p[j],
                              "null_95pct": np.percentile(null[:, j], 95), "n_perm": len(null)})
        prim = pd.DataFrame(rows_)
        prim["p_holm"] = holm(prim["p_perm_one_sided"].values)
        prim["consistent"] = np.isclose(prim["r_reported"], prim["r_permutation_statistic"], atol=1e-9)
        prim.to_csv(pfile, index=False)
    log(prim.round(4).to_string())

    # Non-inferiority of early windows (fixed sequence) + two-way bootstrap
    ni = []
    for dn, fname, sch in (("EYE", "Eye", "T3"), ("EYE", "Eye", "T1"),
                           ("MM", "All (Eye+EEG+HR)", "T3"), ("MM", "All (Eye+EEG+HR)", "T1")):
        P = PR[(dn, fname, sch, "ridge", "dg")]
        m = mask_for((dn, fname))
        passed = True
        for wi in (3, 2, 1, 0):
            o = rwv(P[:, wi], D[dn].rows, m, P[:, W100])
            ok = bool(o["d_lo_one_sided"] > -NI_MARGIN)
            passed = passed and ok
            ni.append({"dataset": dn, "features": fname, "scheme": sch, "window": WINDOWS[wi],
                       "r_window": o["r"], "r_100": o["r2"], "delta_r": o["delta"],
                       "lo95_one_sided": o["d_lo_one_sided"], "lo95": o["d_lo"], "hi95": o["d_hi"],
                       "ratio_to_full": o["r"] / o["r2"] if o["r2"] > 0 else np.nan,
                       "noninferior_at_margin": ok, "noninferior_fixed_sequence": passed})
    ni = pd.DataFrame(ni)
    ni.to_csv(os.path.join(TAB, "noninferiority_early_vs_full.csv"), index=False)
    tw = []
    for dn, fname in (("EYE", "Eye"), ("MM", "All (Eye+EEG+HR)")):
        for sch in ("T1", "T3"):
            P = PR[(dn, fname, sch, "ridge", "dg")]
            for wi in (W15, W100):
                o1 = rwv(P[:, wi], D[dn].rows, mask_for((dn, fname)))
                o2 = rwv(P[:, wi], D[dn].rows, mask_for((dn, fname)), n_boot=N_BOOT2, two_way=True,
                         seed=SEED + 11)
                tw.append({"dataset": dn, "features": fname, "scheme": sch, "window": WINDOWS[wi],
                           "r": o1["r"], "learner_boot_lo": o1["r_lo"], "learner_boot_hi": o1["r_hi"],
                           "two_way_boot_lo": o2["r_lo"], "two_way_boot_hi": o2["r_hi"],
                           "n_videos": int(D[dn].rows["video"][mask_for((dn, fname))].nunique())})
    tw = pd.DataFrame(tw)
    tw.to_csv(os.path.join(TAB, "two_way_bootstrap.csv"), index=False)

    # Between / within decomposition (mixed models; development learners)
    log("Mixed-effects decomposition")
    mx = []
    for dn, feats in (("EYE", EYE_ALL), ("MM", EEG_ALL + HR_ALL)):
        ds = D[dn]
        rows = ds.rows
        dev = (rows["role"] == "dev").values
        for wi in (W15, W100):
            X = build_X(ds, wi, np.zeros(len(rows), bool), dev, feats, "dg")
            df = rows[dev].copy()
            for j, f in enumerate(feats):
                df[f] = X[dev, j]
                mx.append({"dataset": dn, "predictor": f, "window": WINDOWS[wi],
                           **mixed_within_between(df, f)})
    for dn, fname in (("EYE", "Eye"), ("MM", "All (Eye+EEG+HR)")):
        P = PR[(dn, fname, "T1", "ridge", "dg")]
        rows = D[dn].rows
        dev = (rows["role"] == "dev").values
        for wi in (W15, W100):
            df = rows[dev].copy()
            df["pred"] = np.nanmean(P[:, wi], 0)[dev]
            mx.append({"dataset": dn, "predictor": f"OOF prediction ({ {'Eye': 'eye', 'All (Eye+EEG+HR)': 'all modalities'}[fname]})", "window": WINDOWS[wi],
                       **mixed_within_between(df, "pred")})
    mx = pd.DataFrame(mx)
    for c in ("within", "between"):
        fm = ~mx["predictor"].str.startswith("OOF") & mx[f"p_{c}"].notna()
        mx.loc[fm, f"q_{c}"] = stats.false_discovery_control(np.clip(mx.loc[fm, f"p_{c}"].values, 0, 1))
    mx["max_plausible_abs_within"] = np.maximum(mx["b_within_lo"].abs(), mx["b_within_hi"].abs())
    mx.to_csv(os.path.join(TAB, "mixed_between_within.csv"), index=False)

    # Feature reliability
    fr = []
    for dn, feats in (("EYE", EYE_ALL + EYE_DENS + ["isc_gaze_lag"]), ("MM", EEG_ALL + HR_ALL)):
        dsf = full[dn]
        rows = dsf.rows
        dev = (rows["role"] == "dev").values
        none = np.zeros(len(rows), bool)
        F1, P1 = dsf.segment_features(0, 0.5)
        F2, P2 = dsf.segment_features(0.5, 1.0)
        X1 = build_X(dsf, 0, none, dev, feats, "dg", F=F1, PW=P1)
        X2 = build_X(dsf, 0, none, dev, feats, "dg", F=F2, PW=P2)
        X = build_X(dsf, W100, none, dev, feats, "dg")
        df = pd.DataFrame(X[dev], columns=feats)
        df["pid"] = rows["pid"].values[dev]
        for j, f in enumerate(feats):
            fr.append({"dataset": dn, "feature": f,
                       "split_half_r_first_vs_second_half": _r(X1[dev, j], X2[dev, j]),
                       "between_learner_variance_share":
                           float(df.groupby("pid")[f].transform("mean").var() / df[f].var()),
                       "r_with_relative_score_100": _r(X[dev, j], rows["yz"].values[dev])})
    fr = pd.DataFrame(fr)
    fr.to_csv(os.path.join(TAB, "feature_reliability.csv"), index=False)

    # Temporal CNN
    cfile = os.path.join(CACHE_M, "cnn.pkl")
    if os.path.exists(cfile) and not FORCE:
        with open(cfile, "rb") as fh:
            CNN = pickle.load(fh)
    else:
        log("Temporal CNN")
        CNN = {}
        for dn, ue in (("EYE", False), ("MM", True)):
            for s, nr in (("T1", 1 if QUICK else 3), ("T3", 1)):
                CNN[(dn, s)] = np.stack([cnn_cv(full[dn], s, ue, rep) for rep in range(nr)])
        with open(cfile, "wb") as fh:
            pickle.dump(CNN, fh)
    cnn_res = pd.DataFrame([dict(dataset=dn, features="Eye" if dn == "EYE" else "Eye+EEG", scheme=s,
                                 model="cnn", window=w,
                                 **summarize(P[:, wi], D[dn].rows, (D[dn].rows["role"] == "dev").values,
                                             two_way=(s == "T3")))
                            for (dn, s), P in CNN.items() for wi, w in enumerate(WINDOWS)])
    cnn_res.to_csv(os.path.join(TAB, "results_cnn.csv"), index=False)

    # Extended features and algorithms: evaluated on the original 70 % development
    # sample (exploratory family; not recomputed for the pooled sample, see Supplement S8)
    newm = pd.read_csv(os.path.join(ORIGINAL_SPLIT, "new_methods_comparison.csv"))
    newm.to_csv(os.path.join(TAB, "new_methods_comparison.csv"), index=False)
    REV = run_extended_analyses(D, full, PR, res, None, mask_for, rel, None)
    REV["new_methods_comparison"] = newm

    # Validation subset and Exp 5 condition shift
    log("Exp 5 condition shift")
    conf = []
    for dn, fname, feats in (("EYE", "Eye", EYE_ALL), ("MM", "All (Eye+EEG+HR)", ALLF)):
        ds = D[dn]
        rows = ds.rows
        for sch in ("T5",):
            for pol in ("cell", "other_cohort"):
                pr = cv_predict(ds, feats, sch, policy=pol)
                te = np.zeros(len(rows), bool)
                for _, t, _ in final_splits(ds, sch):
                    te[t] = True
                for wi in range(len(WINDOWS)):
                    p = np.where(te, pr[wi], np.nan)
                    o = rwv(p, rows, te)
                    o.pop("r_rep", None)
                    conf.append(dict(dataset=dn, features=fname, scheme=sch, reference=pol, window=WINDOWS[wi],
                                     AUC=auc_wcell(p, rows, te),
                                     p_perm=test_label_permutation(p, rows, te, N_PERM, SEED + 17),
                                     **o, **describe_decomposition(p, rows, te)))
    conf = pd.DataFrame(conf)
    conf.to_csv(os.path.join(TAB, "condition_shift_exp5.csv"), index=False)
    # within-learner gaze ISC in the subset held out under the original 70/30 split (static)
    c3 = pd.read_csv(os.path.join(ORIGINAL_SPLIT, "validation_subset_within_learner_gaze_isc.csv"))

    # Calibration of at-risk classification, with learner-bootstrap CIs
    calfile = os.path.join(CACHE_M, "calibration.pkl")
    if os.path.exists(calfile) and not FORCE:
        with open(calfile, "rb") as fh:
            cal, cal_curves = pickle.load(fh)
    else:
        log("Calibration")
        jobs = [(dn, feats, sch) for dn, feats in (("EYE", EYE_ALL), ("MM", ALLF))
                for sch in ("T1", "T3", "T4", "T5")]
        outs = Parallel(n_jobs=N_JOBS)(delayed(cv_predict)(D[dn], feats, sch, model="logit",
                                                           windows=[W15, W100]) for dn, feats, sch in jobs)
        cal, cal_curves = [], {}

        def calib(pp, yb):
            lg = np.log(pp / (1 - pp))
            cs = LogisticRegression(C=1e6).fit(lg[:, None], yb)
            bins = np.quantile(pp, np.linspace(0, 1, 6))
            bi = np.clip(np.digitize(pp, bins[1:-1]), 0, 4)
            ece = sum((bi == b).mean() * abs(pp[bi == b].mean() - yb[bi == b].mean())
                      for b in range(5) if (bi == b).any())
            br = brier_score_loss(yb, pp)
            bref = brier_score_loss(yb, np.full(len(yb), yb.mean()))
            return {"AUC_pooled": roc_auc_score(yb, pp), "brier": br, "brier_skill": 1 - br / bref,
                    "ECE": ece, "cal_slope": cs.coef_[0, 0], "cal_intercept": cs.intercept_[0]}, \
                [(pp[bi == b].mean(), yb[bi == b].mean()) for b in range(5) if (bi == b).any()]
        for (dn, feats, sch), pr in zip(jobs, outs):
            rows = D[dn].rows
            for wi in (W15, W100):
                p = pr[wi]
                m = ~np.isnan(p) & ~np.isnan(rows["risk"].values.astype(float))
                yb = rows["risk"].values[m].astype(int)
                pp = np.clip(p[m], 1e-4, 1 - 1e-4)
                pid = rows["pid"].values[m]
                est, curve = calib(pp, yb)
                u, inv = np.unique(pid, return_inverse=True)
                rng = np.random.default_rng(SEED + 23)
                bs = []
                for _ in range(200 if QUICK else 1000):
                    take = np.concatenate([np.where(inv == i)[0] for i in rng.integers(0, len(u), len(u))])
                    if 0 < yb[take].sum() < len(take):
                        bs.append(calib(pp[take], yb[take])[0])
                bs = pd.DataFrame(bs)
                row = dict(dataset=dn, scheme=sch, window=WINDOWS[wi], n=int(m.sum()), base_rate=yb.mean(),
                           AUC_within_cell=auc_wcell(-p, rows, m), **est)  # p = P(at risk): negate
                for k in ("AUC_pooled", "brier_skill", "ECE", "cal_slope", "cal_intercept"):
                    row[f"{k}_lo"], row[f"{k}_hi"] = np.nanpercentile(bs[k], [2.5, 97.5])
                cal.append(row)
                cal_curves[(dn, sch, WINDOWS[wi])] = curve
        cal = pd.DataFrame(cal)
        with open(calfile, "wb") as fh:
            pickle.dump((cal, cal_curves), fh)
    cal.to_csv(os.path.join(TAB, "calibration.csv"), index=False)

    # Subgroups (evaluation subsets of the main T1/T3 predictions)
    bk = []
    for dn, fname in (("EYE", "Eye"), ("MM", "All (Eye+EEG+HR)")):
        rows = D[dn].rows
        dev = (rows["role"] == "dev").values
        cond = rows["exp"].map({1: "intentional", 3: "intentional", 4: "incidental", 5: "intervention"}).values
        for sch in ("T1", "T3"):
            P = PR[(dn, fname, sch, "ridge", "dg")]
            for wi in (W15, W100):
                for lev, vals in (("experiment", rows["exp"].astype(str).values), ("condition", cond),
                                  ("video", rows["video"].values)):
                    for v in np.unique(vals[dev]):
                        mm = dev & (vals == v)
                        o = rwv(P[:, wi], rows, mm, n_boot=500)
                        bk.append(dict(dataset=dn, scheme=sch, window=WINDOWS[wi], level=lev, value=v,
                                       n=int(mm.sum()), n_learners=o.get("n_learners"), r=o.get("r"),
                                       r_lo=o.get("r_lo"), r_hi=o.get("r_hi")))
    bk = pd.DataFrame(bk)
    bk.to_csv(os.path.join(TAB, "subgroup_performance.csv"), index=False)

    # Sealed Exp 2 predictions (label-blind)
    seal = sealed_exp2_predictions(W, traits, holdout, D)
    S["sealed_exp2"] = seal
    S["sealed_exp2_evaluation"] = evaluate_sealed_exp2()
    log("sealed Exp 2 predictions", seal)

    # Simulation of validation leakage (methods illustration; independent of the data)
    REV.update(run_leakage_simulation())

    # Figures, values, key results
    make_figures(D, res, ni, mx, conf, cal_curves, cnn_res, A, val, comps, tw, rel, ver, bk, REV)
    make_figures_extended(D, res, REV, rel, cal_curves)
    make_main_figures(D, res, REV)
    VAL.update(build_values(D, desc, rel, ver, sca, val, res, prim, ni, mx, fr, conf, c3, cal, cnn_res,
                            secs, comps, ab, bk, tw, splitvar, seal, S, gamma))
    VAL.update(post_tables())
    with open(os.path.join(OUT, "results_values.json"), "w", encoding="utf8") as fh:
        json.dump(VAL, fh, indent=1, ensure_ascii=False, default=str)
    write_key_results(desc, rel, ver, sca, val, res, prim, ni, mx, fr, conf, c3, cal, cnn_res, secs,
                      comps, ab, bk, tw, splitvar, S)
    with open(os.path.join(OUT, "key_results.md"), "a", encoding="utf8") as fh:
        fh.write("\n\n# Extended analyses (exploratory)\n")
        for k, v in REV.items():
            fh.write(f"\n\n## {k}\n" + md_table(v, 3))
    S["runtime_min"] = round((time.time() - t0) / 60, 1)
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(S, fh, indent=1, default=str)
    log(f"done in {S['runtime_min']} min")


# %% Figures (PDF + SVG + PNG/TIFF + source-data CSV)
# Every figure is drawn at its print size (full page width 174 mm = 6.85 in) with type set in
# points and inserted at 100 %: tick labels 8 pt, axis labels and titles 9 pt, legends and
# annotations 7.5-10 pt (Springer asks for 8-12 pt lettering).
FIG_W = 6.85
FS_TICK, FS_LABEL, FS_TITLE, FS_LEGEND, FS_MIN, FS_MAX = 8, 9, 9, 7.5, 7.5, 10
plt.rcParams.update({"font.size": 8, "axes.labelsize": FS_LABEL, "axes.titlesize": FS_TITLE,
                     "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "legend.fontsize": FS_LEGEND,
                     "lines.linewidth": 1.2, "lines.markersize": 4, "savefig.dpi": 600})


def _print_size(fig):
    """Bring a finished figure to its print size and re-fit the layout: figures drawn wider
    than the page are reflowed to 174 mm (line widths and markers scaled with them), every
    text element gets its print size by role, then the layout is fitted once, titles/axis
    labels wider than their panel are wrapped and colliding x tick labels rotated, the layout
    is fitted again and legends placed below a panel are moved under its axis labels."""
    import textwrap
    W, H = fig.get_size_inches()
    k = min(1.0, FIG_W / W)
    if k < 0.999:
        fig.set_size_inches(W * k, H * k * 1.2)
        for ln in fig.findobj(matplotlib.lines.Line2D):
            ln.set_linewidth(ln.get_linewidth() * k ** 0.5)
            ln.set_markersize(ln.get_markersize() * k ** 0.5)
            ln.set_markeredgewidth(ln.get_markeredgewidth() * k ** 0.5)
        for c in fig.findobj(matplotlib.collections.Collection):
            if isinstance(c, matplotlib.collections.PathCollection) and len(c.get_sizes()):
                c.set_sizes(c.get_sizes() * k)
            elif isinstance(c, matplotlib.collections.LineCollection):
                c.set_linewidths(np.asarray(c.get_linewidths()) * k ** 0.5)
    role = {}
    for a in fig.get_axes():
        for t in a.get_xticklabels() + a.get_yticklabels():
            role[id(t)] = FS_TICK
        a.tick_params(labelsize=FS_TICK)
        for t in (a.xaxis.label, a.yaxis.label):
            role[id(t)] = FS_LABEL
        for t in (a.title, a._left_title, a._right_title):
            role[id(t)] = FS_TITLE
    for leg in [a.get_legend() for a in fig.get_axes()] + list(fig.legends):
        if leg is not None:
            for t in leg.get_texts() + [leg.get_title()]:
                role[id(t)] = FS_LEGEND
    for t in fig.findobj(matplotlib.text.Text):
        t.set_fontsize(role.get(id(t), min(FS_MAX, max(FS_MIN, t.get_fontsize()))))
    axes = [a for a in fig.get_axes() if a.axison]
    gridded = bool(axes) and all(a.get_subplotspec() is not None for a in fig.get_axes())

    # figure legends anchored inside the bottom edge ('lower ...') need room; legends hung below
    # the figure ('upper center' at y = 0) extend the saved bounding box instead
    reserve = any(lg._loc in (3, 4, 8) for lg in fig.legends)

    def layout():
        if gridded:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fig.tight_layout(rect=(0, 0.07, 1, 1) if reserve else (0, 0, 1, 1))

    def fit(t, room, r, vertical=False):
        txt = t.get_text()
        e = t.get_window_extent(r)
        w = e.height if vertical else e.width
        if not txt or w <= room:
            return
        flat = " ".join(txt.split())
        longest = max(len(l) for l in txt.split("\n"))          # characters on the widest line
        t.set_text(textwrap.fill(flat, max(8, int(longest * room / w) - 1)))
    layout()
    r = fig.canvas.get_renderer()
    for a in axes:
        box = a.get_window_extent(r)
        fit(a.title, 1.05 * box.width, r)
        fit(a.xaxis.label, 1.0 * box.width, r)
        fit(a.yaxis.label, 1.0 * box.height, r, vertical=True)
        ticks = [t for t in a.get_xticklabels() if t.get_text()]
        ext = [t.get_window_extent(r) for t in ticks]
        if any(e1.x1 > e2.x0 + 1 for e1, e2 in zip(ext, ext[1:])):          # colliding tick labels
            for t in ticks:
                t.set_text(" ".join(t.get_text().split()))
                t.set_rotation(35)
                t.set_ha("right")
                t.set_rotation_mode("anchor")
            a.set_xticklabels([t.get_text() for t in ticks], rotation=35, ha="right", rotation_mode="anchor")
    layout()
    r = fig.canvas.get_renderer()
    for a in axes:                                                        # legends below the panel
        leg = a.get_legend()
        box = a.get_window_extent(r)
        if leg is None or leg.get_bbox_to_anchor().y0 >= box.y0:
            continue
        deco = [a.xaxis.label.get_window_extent(r)] + [t.get_window_extent(r) for t in a.get_xticklabels()
                                                        if t.get_text()]
        bottom = min(d.y0 for d in deco)
        anc = leg.get_bbox_to_anchor().transformed(a.transAxes.inverted())
        leg.set_bbox_to_anchor((anc.x0, min(anc.y0, (bottom - box.y0) / box.height - 0.02)), transform=a.transAxes)


# supplementary figures that duplicate tables or belong to analyses not reported in the supplement
DROPPED_FIGS = {"figS1_estimands", "figS2_exp2_label_audit", "figS8_modalities_models", "figS9_baselines",
                "figS10_extended_methods", "figS11_between_within", "figS12_decision_curves_calibration",
                "figS13_decision_example", "figS14_condition_shift"}
FIG_RENAME = {"figS3_synchrony_validity": "figS1_synchrony_validity", "figS4_noninferiority": "figS2_noninferiority",
              "figS5_reliability": "figS3_reliability", "figS6_uncertainty_decomposition": "figS4_uncertainty_decomposition",
              "figS7_leave_one_video_out": "figS5_leave_one_video_out"}


def save_figure(fig, name, data=None):
    """Save PDF (vector), SVG (editable), PNG and TIFF (600 dpi) at print size, plus the
    plotted values as CSV."""
    from PIL import Image
    if name in DROPPED_FIGS:
        plt.close(fig)
        return
    name = FIG_RENAME.get(name, name)
    _print_size(fig)
    kw = dict(bbox_inches="tight", pad_inches=0.01)
    png = os.path.join(FIG, name + ".png")
    fig.savefig(png, dpi=600, **kw)
    fig.savefig(os.path.join(FIG, name + ".svg"), **kw)
    fig.savefig(os.path.join(FIG, name + ".pdf"), **kw)
    plt.close(fig)
    im = Image.open(png)
    w_in = im.size[0] / 600
    if w_in > FIG_W + 0.06:
        log(f"warning: {name} is {w_in:.2f} in wide (page width {FIG_W} in)")
    bg = Image.new("RGB", im.size, "white")
    bg.paste(im, mask=im.getchannel("A") if im.mode == "RGBA" else None)
    bg.save(os.path.join(FIG, name + ".tif"), compression="tiff_lzw", dpi=(600, 600))
    if data is not None:
        data.to_csv(os.path.join(FIG, name + "_source_data.csv"), index=False)


def topo(ax, vals, title):
    el = pd.read_csv(os.path.join(DATA, "Experiment 3", "sub-01", "ses-01", "eeg",
                                  "sub-01_ses-01_electrodes.tsv"), sep="\t").set_index("name")
    xyz = el.loc[eeg_labels()][["x", "y", "z"]].values
    th = np.arccos(np.clip(xyz[:, 2] / np.linalg.norm(xyz, axis=1), -1, 1))
    ph = np.arctan2(xyz[:, 1], xyz[:, 0])
    px, py = -th * np.sin(ph), th * np.cos(ph)
    from scipy.interpolate import griddata
    gx, gy = np.meshgrid(np.linspace(-1.9, 1.9, 120), np.linspace(-1.9, 1.9, 120))
    gz = griddata((px, py), vals, (gx, gy), method="cubic")
    gz[np.hypot(gx, gy) > 1.85] = np.nan
    v = np.nanmax(np.abs(vals))
    ax.contourf(gx, gy, gz, 20, cmap="RdBu_r", vmin=-v, vmax=v)
    ax.add_patch(plt.Circle((0, 0), 1.85, fill=False, color=INK2, lw=1))
    ax.plot([-0.15, 0, 0.15], [1.83, 2.05, 1.83], color=INK2, lw=1)
    ax.scatter(px, py, s=2, color=INK2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=9)


def _wx(ax):
    ax.set_xticks(range(len(WINDOWS)))
    ax.set_xticklabels([WLAB.get(w_, w_) for w_ in WINDOWS])
    ax.set_xlabel("Observed portion of video")


def make_figures(D, res, ni, mx, conf, cal_curves, cnn_res, A, val, comps, tw, rel, ver, bk, REV=None):
    log("Section 13: figures")
    x = np.arange(len(WINDOWS))

    def sel(**k):
        m = np.ones(len(res), bool)
        for a, b in k.items():
            m &= (res[a] == b).values
        return res[m].set_index("window").reindex(WINDOWS)

    def cr(dn, sch, w, pol="cell", col="r"):
        g = conf[(conf["dataset"] == dn) & (conf["scheme"] == sch) & (conf["window"] == w)
                 & (conf["reference"] == pol)]
        return g[col].iloc[0] if len(g) else np.nan

    # Deployable vs retrospective baselines (T3; Exp 1 domain rows are T1)
    fig, axs = plt.subplots(2, 1, figsize=(FIG_W, 5.4), sharex=True,
                            gridspec_kw={"height_ratios": [10, 10]})
    src = []
    short = {"Pre-session characteristics": "Pre-session characteristics",
             "Reference-free eye (no other viewers)": "Reference-free eye features",
             "Gaze ISC only": "Gaze ISC only", "Conventional EEG band power (no other viewers)": "EEG band power (reference-free)",
             "EEG ISC C1 only": "EEG ISC component 1 only", "Eye": "Eye features (with references)",
             "All (Eye+EEG+HR)": "Eye + EEG + HR features", "Pre-session characteristics + current physiology":
             "Pre-session + physiology", "E1: pre-video domain test": "Exp 1: pre-video domain test",
             "E1: domain test + current eye": "Exp 1: domain test + eye",
             "Retrospective profile: other-video physiology": "Retrospective: other-video physiology",
             "Retrospective profile: other-video scores": "Retrospective: other-video scores",
             "Retrospective profile: other-video scores + current physiology": "Retrospective: scores + physiology"}
    for ax, dn in zip(axs, ("EYE", "MM")):
        cur = "Eye" if dn == "EYE" else "All (Eye+EEG+HR)"
        items = [("Pre-session characteristics", "T3", "dg"),
                 ("Reference-free eye (no other viewers)", "T3", "conv"),
                 ("Gaze ISC only", "T3", "dg")]
        if dn == "MM":
            items += [("Conventional EEG band power (no other viewers)", "T3", "conv"), ("EEG ISC C1 only", "T3", "dg")]
        items += [(cur, "T3", "dg"), ("Pre-session characteristics + current physiology", "T3", "dg")]
        if dn == "EYE":
            items += [("E1: pre-video domain test", "T1", "dg"), ("E1: domain test + current eye", "T1", "dg")]
        items += [("Retrospective profile: other-video physiology", "T3", "dg"),
                  ("Retrospective profile: other-video scores", "T3", "dg"),
                  ("Retrospective profile: other-video scores + current physiology", "T3", "dg")]
        yy = np.arange(len(items))
        for j, (w, col) in enumerate((("15s", COL_EYE_LIGHT), ("100%", COL_EYE))):
            v, lo, hi = [], [], []
            for nm, sch, mode in items:
                g = res[(res["dataset"] == dn) & (res["features"] == nm) & (res["scheme"] == sch)
                        & (res["window"] == w) & (res["mode"] == mode) & (res["model"] == "ridge")]
                v.append(g["r"].iloc[0] if len(g) else np.nan)
                lc, hc = ("r_lo2", "r_hi2") if sch == "T3" else ("r_lo", "r_hi")   # same intervals as Table 4
                lo.append(g[lc].iloc[0] if len(g) else np.nan)
                hi.append(g[hc].iloc[0] if len(g) else np.nan)
                src.append({"panel": dn, "model": nm, "scheme": sch, "window": w, "r": v[-1], "r_lo": lo[-1], "r_hi": hi[-1]})
            v, lo, hi = map(np.array, (v, lo, hi))
            ax.errorbar(v, yy + (j - 0.5) * 0.25, xerr=[v - lo, hi - v], fmt="o", ms=3, color=col, lw=0.9,
                        label="first 15 s" if w == "15s" else "full video")
        ax.axvline(0, color=INK2, lw=0.7)
        nret = 3
        ax.axhspan(len(items) - nret - 0.5, len(items) - 0.5, color="#f1f1ef", zorder=0)
        ax.set_yticks(yy)
        ax.set_yticklabels([short.get(nm, nm) for nm, _, _ in items])
        ax.set_ylim(len(items) - 0.5, -0.5)
        ax.set_title({"EYE": "a  Eye cohort (Exp 1+3+4)", "MM": "b  Multimodal cohort (Exp 3+4)"}[dn], loc="left")
    axs[1].set_xlabel("Within-video r [95% CI]")
    fig.legend(*axs[0].get_legend_handles_labels(), ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout()
    save_figure(fig, "figS9_baselines", pd.DataFrame(src))

    # Between vs within learners (mixed models)
    fig, axs = plt.subplots(1, 2, figsize=(FIG_W, 3.4))
    src = []
    for ax, dn in zip(axs, ("EYE", "MM")):
        g = mx[(mx["dataset"] == dn) & (mx["window"] == "100%")].dropna(subset=["b_within"])
        g = g.iloc[np.argsort(-np.abs(g["b_between"].values))][:12]
        src.append(g.assign(panel=dn))
        yy = np.arange(len(g))
        ax.errorbar(g["b_between"], yy - 0.15, xerr=[g["b_between"] - g["b_between_lo"],
                    g["b_between_hi"] - g["b_between"]], fmt="o", color=INK, ms=3, lw=0.9, label="between learners")
        ax.errorbar(g["b_within"], yy + 0.15, xerr=[g["b_within"] - g["b_within_lo"],
                    g["b_within_hi"] - g["b_within"]], fmt="s", color=C_GREY, ms=3, lw=0.9,
                    label="within learner (video-specific)")
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_yticks(yy)
        ax.set_yticklabels([p_.replace("OOF prediction (all modalities)", "OOF prediction (all)") for p_ in g["predictor"]])
        ax.invert_yaxis()
        ax.set_xlabel("Coefficient [95% CI]")
        ax.set_title({"EYE": "a  Eye cohort", "MM": "b  Multimodal cohort"}[dn], loc="left")
    fig.legend(*axs[0].get_legend_handles_labels(), ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout()
    save_figure(fig, "figS11_between_within", pd.concat(src))

    # Generalisation across schemes; Exp 5 condition shift
    fig, axs = plt.subplots(1, 2, figsize=(FIG_W, 3.3), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axs[0]
    xs = np.arange(len(SCHEMES) + 1)
    labs = ["Random\nrows", "New\nlearners", "New\nvideos", "New l.\n+ videos", "New\ncohort", "Exp 5"]
    src = []
    for j, (dn, f, mode, col, lab) in enumerate((("EYE", "Eye", "conv", "#9fc2ee", "Eye, conventional"),
                                                 ("EYE", "Eye", "dg", C1_, "Eye, stimulus-referenced"),
                                                 ("MM", "All (Eye+EEG+HR)", "conv", COL_MM_LIGHT, "All, conventional"),
                                                 ("MM", "All (Eye+EEG+HR)", "dg", COL_MM, "All, stimulus-referenced"))):
        v = [sel(dataset=dn, features=f, scheme=s, model="ridge", mode=mode).loc["100%", "r"] for s in SCHEMES]
        v += [cr(dn, "T5", "100%")] if mode == "dg" else [np.nan]
        ax.bar(xs + (j - 1.5) * 0.2, v, 0.18, color=col, label=lab)
        src += [{"panel": "a", "series": lab, "scheme": l_.replace("\n", " "), "r": vv} for l_, vv in zip(labs, v)]
    ax.axhline(0, color=INK2, lw=0.8)
    ax.axvline(4.5, color=C_GREY, lw=0.8, ls=":")
    ax.set_xticks(xs)
    ax.set_xticklabels(labs)
    ax.set_ylabel("Within-video r (full video)")
    ax.set_title("a  Schemes and Exp 5", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=1)
    ax = axs[1]
    for j, (dn, col) in enumerate((("EYE", COL_EYE), ("MM", COL_MM))):
        for k, pol in enumerate(("cell", "other_cohort")):
            v = [cr(dn, "T5", w, pol) for w in WINDOWS]
            lab = (f"{'Eye' if dn == 'EYE' else 'All'}: "
                   f"{'adaptive (Exp 5 viewers)' if pol == 'cell' else 'non-adaptive (training cohorts)'}")
            ax.bar(x + (2 * j + k - 1.5) * 0.2, v, 0.18, color=col if pol == "cell" else "white",
                   edgecolor=col, hatch=None if pol == "cell" else "//", label=lab)
            src += [{"panel": "b", "series": lab, "window": w, "r": vv} for w, vv in zip(WINDOWS, v)]
    ax.axhline(0, color=INK2, lw=0.8)
    _wx(ax)
    ax.set_ylabel("Within-video r")
    ax.set_title("b  Exp 5: reference viewers", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=1)
    fig.tight_layout()
    save_figure(fig, "figS14_condition_shift", pd.DataFrame(src))

    # (the Exp 2 label audit figure is drawn in run_outcome_audit)
    # Fig. S1: CorrCA maps and construct validity
    fig = plt.figure(figsize=(FIG_W, 4.6))
    for j in range(3):
        topo(fig.add_axes([0.06 + j * 0.31, 0.6, 0.26, 0.36]), A[:, j], f"CorrCA component {j + 1}")
    vd = pd.read_csv(os.path.join(TAB, "validity_isc_per_subject.csv"))
    for k, (e, f, lab, col) in enumerate([(3, "isc_eeg1", "EEG ISC C1 (Exp 3)", COL_EEG),
                                          (1, "isc_gaze", "Gaze ISC (Exp 1)", C1_),
                                          (3, "isc_hr", "Heart-rate ISC (Exp 3)", COL_HR)]):
        g = vd[(vd["exp"] == e) & (vd["feature"] == f)]
        a = fig.add_axes([0.1 + k * 0.32, 0.08, 0.24, 0.36])
        m = g.groupby(["sub", "ses"])["isc"].mean().unstack().dropna()
        for _, rr in m.iterrows():
            a.plot([0, 1], [rr[1], rr[2]], color=C_GREY, lw=0.6, alpha=0.6)
        a.plot([0, 1], [m[1].mean(), m[2].mean()], color=col, lw=1.8, marker="o", ms=5)
        v = val[(val["exp"] == e) & (val["feature"] == f)].iloc[0]
        a.set_xticks([0, 1])
        a.set_xticklabels(["Attend", "Distract"])
        a.set_xlim(-0.3, 1.3)
        a.set_title(f"{lab}\nd$_z$ = {v['cohen_dz']:.2f}, p {'< .001' if v['p'] < 0.001 else '= ' + p_apa(v['p'])}")
        if k == 0:
            a.set_ylabel("ISC")
    save_figure(fig, "figS3_synchrony_validity", vd)

    # Modality ablation, added features, models
    fig = plt.figure(figsize=(FIG_W, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15])
    axs = [fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    ax = axs[0]
    sets = ["Eye", "EEG", "HR", "Eye+EEG", "Eye+HR", "EEG+HR", "All (Eye+EEG+HR)", "Synchrony only"]
    src = []
    for j, (sch, w, col) in enumerate((("T1", "15s", "#9fc2ee"), ("T1", "100%", C1_),
                                       ("T3", "15s", COL_MM_LIGHT), ("T3", "100%", COL_MM))):
        v = [sel(dataset="MM", features=s_, scheme=sch, model="ridge", mode="dg").loc[w, "r"] for s_ in sets]
        ax.bar(np.arange(len(sets)) + (j - 1.5) * 0.2, v, 0.18, color=col, label=f"{SCHEME_LABEL[sch]}, {w}")
        src += [{"panel": "a", "set": s_, "scheme": sch, "window": w, "r": vv} for s_, vv in zip(sets, v)]
    ax.set_xticks(np.arange(len(sets)))
    ax.set_xticklabels([s_.replace(" (Eye+EEG+HR)", "").replace(" only", "\nonly") for s_ in sets])
    ax.axhline(0, color=INK2, lw=0.7)
    ax.set_ylabel("Within-video r")
    ax.set_ylim(top=0.62)
    ax.set_title("a  Modality ablation (matched sample, Exp 3+4)", loc="left")
    ax.legend(loc="upper left", ncol=2)
    ax = axs[1]
    for f, col in (("Synchrony only", COL_MM), ("Synchrony + EEG spectral", COL_EEG),
                   ("Synchrony + permuted EEG spectral", C_GREY)):
        for sch, ls in (("T1", "-"), ("T3", "--")):
            g = sel(dataset="MM", features=f, scheme=sch, model="ridge", mode="dg")
            ax.plot(x, g["r"], color=col, ls=ls, marker="o", ms=3,
                    label=f"{f.replace('Synchrony', 'sync.').replace('permuted', 'perm.')}, {SCHEME_LABEL[sch].lower()}")
            src += [{"panel": "b", "set": f, "scheme": sch, "window": w, "r": vv} for w, vv in zip(WINDOWS, g["r"])]
    ax.axhline(0, color=INK2, lw=0.8)
    _wx(ax)
    ax.set_ylabel("Within-video r")
    ax.set_title("b  EEG spectral vs permuted features", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=1)
    ax = axs[2]
    for dn, f, col in (("EYE", "Eye", COL_EYE), ("MM", "All (Eye+EEG+HR)", COL_MM)):
        lab = "Eye" if dn == "EYE" else "All"
        for model, ls, mk in (("ridge", "-", "o"), ("gbm", "--", "s")):
            g = sel(dataset=dn, features=f, scheme="T1", model=model, mode="dg")
            ax.plot(x, g["r"], color=col, ls=ls, marker=mk, ms=4, label=f"{lab} {'ridge' if model == 'ridge' else 'boosting'}")
            src += [{"panel": "c", "set": f"{lab} {model}", "window": w, "r": vv} for w, vv in zip(WINDOWS, g["r"])]
        g = cnn_res[(cnn_res["dataset"] == dn) & (cnn_res["scheme"] == "T1")].set_index("window").reindex(WINDOWS)
        ax.plot(x, g["r"], color=col, ls=":", marker="^", ms=4, label=f"{'Eye' if dn == 'EYE' else 'Eye+EEG'} CNN")
        src += [{"panel": "c", "set": f"{lab} cnn", "window": w, "r": vv} for w, vv in zip(WINDOWS, g["r"])]
    ax.axhline(0, color=INK2, lw=0.8)
    _wx(ax)
    ax.set_title("c  Models (new learners)", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2)
    fig.tight_layout()
    save_figure(fig, "figS8_modalities_models", pd.DataFrame(src))



def _short(f, mdl):
    if (f, mdl) in (("Eye", "ridge"), ("All (Eye+EEG+HR)", "ridge")):
        return "Pre-specified model (ridge, pre-specified features)"
    lab = {"Eye": "pre-specified features", "All (Eye+EEG+HR)": "pre-specified features", "Eye+EEG sequences": "Eye+EEG sequences"}.get(f, f)
    return f"{lab} | {MODEL_LABEL.get(mdl, mdl)}"


def make_figures_extended(D, res, REV, rel, cal_curves):
    """Fig. 4 (constraints on generality) and supplementary figures."""
    log("Section 13b: extended figures")
    x = np.arange(len(WINDOWS))

    # Fig. 4: constraints on generality (videos, cohorts)
    fig, axs = plt.subplots(1, 2, figsize=(FIG_W, 3.4), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axs[0]
    pv, vm = REV["video_level_estimates"], REV["video_meta_analysis"]
    g = pv[(pv["dataset"] == "EYE") & (pv["scheme"] == "T3") & (pv["window"] == "100%")].sort_values("r")
    g15 = pv[(pv["dataset"] == "EYE") & (pv["scheme"] == "T3") & (pv["window"] == "15s")].set_index("video")
    yy = np.arange(len(g))
    ax.errorbar(g15.loc[g["video"], "r"], yy + 0.18, xerr=[g15.loc[g["video"], "r"] - g15.loc[g["video"], "r_lo"],
                g15.loc[g["video"], "r_hi"] - g15.loc[g["video"], "r"]], fmt="s", color=COL_EYE_LIGHT, ms=2.8, lw=0.9,
                label="first 15 s")
    ax.errorbar(g["r"], yy - 0.18, xerr=[g["r"] - g["r_lo"], g["r_hi"] - g["r"]], fmt="o", color=COL_EYE, ms=3, lw=0.9,
                label="full video")
    src = [g.assign(panel="a")]
    for j, (w, col) in enumerate((("100%", COL_EYE), ("15s", COL_EYE_LIGHT))):
        mrow = vm[(vm["dataset"] == "EYE") & (vm["scheme"] == "T3") & (vm["window"] == w)].iloc[0]
        yp = len(g) + 0.6 + j * 1.6
        ax.plot([mrow["pi_lo"], mrow["pi_hi"]], [yp, yp], color=col, lw=1.2, ls=":")
        ax.fill([mrow["r_re_lo"], mrow["r_re"], mrow["r_re_hi"], mrow["r_re"]], [yp, yp + 0.3, yp, yp - 0.3],
                color=col)
        src.append(pd.DataFrame([mrow]).assign(panel="a"))
    ax.set_yticks(list(yy) + [len(g) + 0.6, len(g) + 2.2])
    ax.set_yticklabels(list(g["video"]) + ["Mean, full video", "Mean, 15 s"])
    ax.axvline(0, color=INK2, lw=0.7)
    ax.set_xlabel("Within-video r [95% CI]")
    ax.set_title("a  Videos (eye model)", loc="left")
    ax.legend(loc="lower right", handletextpad=0.3, borderaxespad=0.2)
    ax = axs[1]
    cd = REV["cohort_dependence"]
    h = cd[(cd["dataset"] == "EYE") & (cd["window"] == "100%")]
    xx = np.arange(len(h))
    ax.errorbar(xx - 0.12, h["r_T3"], yerr=[h["r_T3"] - h["r_T3_lo2"], h["r_T3_hi2"] - h["r_T3"]], fmt="o",
                color=COL_EYE, ms=3.5, lw=0.9, label="new learners + videos")
    ax.errorbar(xx + 0.12, h["r_T4_test_cohort"], yerr=[h["r_T4_test_cohort"] - h["r_T4_lo"],
                h["r_T4_hi"] - h["r_T4_test_cohort"]], fmt="s", color=COL_EEG, ms=3.5, lw=0.9, label="cohort held out")
    ax.set_xticks(xx)
    ax.set_xticklabels([f"Exp {e}\n{c}\nKR-20 {num_apa(k)}" for e, c, k in zip(h["experiment"], h["condition"],
                                                                                h["quiz_KR20"])])
    ax.axhline(0, color=INK2, lw=0.7)
    ax.set_ylim(-0.1, 0.95)
    ax.set_ylabel("Within-video r [95% CI]")
    ax.set_title("b  Cohorts (eye, full video)", loc="left")
    ax.legend(loc="upper center", ncol=1, handletextpad=0.3, borderaxespad=0.2)
    src.append(h.assign(panel="b"))
    fig.tight_layout()
    save_figure(fig, "fig4_constraints_on_generality", pd.concat(src, ignore_index=True))

    # Fig. S5: leave-one-video-out influence
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    lo = REV["leave_one_video_out"]
    order = list(g["video"])
    for w, col, mk, dy in (("100%", COL_EYE, "o", -0.15), ("15s", COL_EYE_LIGHT, "s", 0.15)):
        q = lo[(lo["dataset"] == "EYE") & (lo["scheme"] == "T3") & (lo["window"] == w)].set_index("video_omitted")
        q = q.reindex(order)
        ax.hlines(yy + dy, 0, q["change"], color=col, lw=2)
        ax.plot(q["change"], yy + dy, mk, color=col, ms=4.5,
                label=f"{'full video' if w == '100%' else 'first 15 s'} (pooled r = {fr2(q['r_all_videos'].iloc[0])})")
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(yy)
    ax.set_yticklabels(order, fontsize=7.5)
    ax.set_xlabel("Change in pooled within-video r when the video is omitted")
    ax.set_ylabel("Omitted video")
    fig.legend(*ax.get_legend_handles_labels(), fontsize=7, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save_figure(fig, "figS7_leave_one_video_out", lo)

    # Extended features and algorithms vs pre-specified ridge (original 70 % sample)
    nmc = REV["new_methods_comparison"]
    fig, axs = plt.subplots(2, 1, figsize=(FIG_W, 7.4), sharex=True, gridspec_kw={"height_ratios": [16, 18]})
    src = []
    for ax, dn in zip(axs, ("EYE", "MM")):
        t = nmc[(nmc["dataset"] == dn) & (nmc["scheme"] == "T3")]
        keys = t[["features", "model", "mode"]].drop_duplicates()
        keys = keys.assign(order=[0 if m_ == "ridge" else 1 for m_ in keys["model"]]).sort_values(["order", "features"])
        items = [tuple(k) for k in keys[["features", "model", "mode"]].values]
        yy_ = np.arange(len(items))
        for j, (w, col) in enumerate((("15s", COL_EYE_LIGHT), ("100%", COL_EYE))):
            v, lo_, hi_ = [], [], []
            for f, mdl, mode in items:
                gg = t[(t["features"] == f) & (t["model"] == mdl) & (t["mode"] == mode) & (t["window"] == w)].iloc[0]
                v.append(gg["r"])
                lo_.append(gg["r_lo2"])
                hi_.append(gg["r_hi2"])
                src.append({"panel": dn, "features": f, "model": mdl, "mode": mode, "window": w, "r": gg["r"],
                            "r_lo2": gg["r_lo2"], "r_hi2": gg["r_hi2"], "r_pre_specified": gg["r_baseline"]})
            v, lo_, hi_ = map(np.array, (v, lo_, hi_))
            ax.errorbar(v, yy_ + (j - 0.5) * 0.3, xerr=[v - lo_, hi_ - v], fmt="o", color=col, ms=3, lw=0.9,
                        label=f"{'first 15 s' if w == '15s' else 'full video'}")
            ax.axvline(t[t["window"] == w]["r_baseline"].iloc[0], color=col, lw=0.9, ls="--")
        ax.axvline(0, color=INK2, lw=0.7)
        ax.set_yticks(yy_)
        ax.set_yticklabels([_short(f, m_).replace("pre-specified features", "pre-specified")
                            + (" [no re-centring]" if mode == "conv" else "") for f, m_, mode in items])
        ax.set_ylim(len(items) - 0.5, -0.5)
        ax.set_title({"EYE": "a  Eye cohort", "MM": "b  Multimodal cohort"}[dn], loc="left")
    axs[1].set_xlabel("Within-video r [95% learner × video CI]")
    fig.legend(*axs[0].get_legend_handles_labels(), ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout()
    save_figure(fig, "figS10_extended_methods", pd.DataFrame(src))

    # Calibration and decision curves of the at-risk classifiers (T3 unless stated)
    fig = plt.figure(figsize=(FIG_W, 5.2))
    gs = fig.add_gridspec(2, 2)
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    scol = {"T1": COL_EEG, "T3": COL_EYE, "T4": INK2, "T5": C_GREY}   # scheme colours as in Fig. 2
    src = []
    ax = axs[0]
    ax.plot([0, 0.8], [0, 0.8], color=INK2, lw=0.8, ls=":")
    for s_, col in scol.items():
        for w, ls in (("100%", "-"), ("15s", "--")):
            cv_ = cal_curves.get(("EYE", s_, w))
            if cv_:
                ax.plot(*zip(*cv_), color=col, ls=ls, marker="o", ms=2.5, lw=1)
                src += [{"panel": "a", "scheme": s_, "window": w, "predicted": a_, "observed": b_} for a_, b_ in cv_]
    ax.set_xlabel("Predicted P(bottom third)")
    ax.set_ylabel("Observed frequency")
    ax.set_title("a  Calibration, eye model", loc="left")
    L2 = matplotlib.lines.Line2D
    hs = [L2([], [], color=col, marker="o", ms=2.5, lw=1,
             label={"T5": "Exp 5 (condition shift)"}.get(s_, SCHEME_LABEL.get(s_, s_))) for s_, col in scol.items()]
    hs += [L2([], [], color=INK2, lw=1, label="full video"), L2([], [], color=INK2, lw=1, ls="--", label="first 15 s")]
    ax.legend(handles=hs, loc="center left", bbox_to_anchor=(1.12, 0.5))
    dcv = REV["decision_curve"]
    for ax, dn, ttl in ((axs[1], "EYE", "b  Decision curve, eye model"), (axs[2], "MM", "c  Decision curve, multimodal model")):
        base_col = COL_EYE if dn == "EYE" else COL_MM
        for w, col in (("15s", COL_EYE_LIGHT if dn == "EYE" else COL_MM_LIGHT), ("100%", base_col)):
            q = dcv[(dcv["dataset"] == dn) & (dcv["window"] == w)]
            ax.plot(q["threshold"], q["net_benefit_model"], color=col, marker="o", ms=2.5, lw=1,
                    label=f"model, {'first 15 s' if w == '15s' else 'full video'}")
        ax.plot(q["threshold"], q["net_benefit_flag_all"], color=C_GREY, ls="--", label="flag all learners")
        ax.axhline(0, color=INK2, lw=0.8, label="flag none")
        ax.set_ylim(-0.1, 0.35)
        ax.set_xlabel("Risk threshold")
        ax.set_ylabel("Net benefit")
        ax.set_title(ttl.replace("Decision curve, ", "").replace("multimodal model", "Multimodal model")
                     .replace("eye model", "Eye model"), loc="left")
        ax.legend(loc="upper right")
    fig.tight_layout()
    save_figure(fig, "figS12_decision_curves_calibration", pd.concat([pd.DataFrame(src), dcv.assign(panel="b,c")]))

    # Fig. S2: early vs full video, paired difference and one-sided lower bounds
    nm = REV["noninferiority_margin_sensitivity"]
    fig, ax = plt.subplots(figsize=(8, 4.0))
    for j, (dn, sch, col, lab) in enumerate((("EYE", "T3", COL_EYE, "Eye, new learners + videos"),
                                            ("EYE", "T1", COL_EYE_LIGHT, "Eye, new learners"),
                                            ("MM", "T3", COL_MM, "All modalities, new learners + videos"),
                                            ("MM", "T1", COL_MM_LIGHT, "All modalities, new learners"))):
        q = nm[(nm["dataset"] == dn) & (nm["scheme"] == sch)].set_index("window").reindex(WINDOWS[:4])
        xx = np.arange(4) + (j - 1.5) * 0.17
        ax.plot(xx, q["delta_r"], "o", color=col, ms=5, label=lab)
        ax.vlines(xx - 0.025, q["lo95_one_sided_learner"], q["delta_r"], color=col, lw=2)
        ax.vlines(xx + 0.025, q["lo95_one_sided_two_way"], q["delta_r"], color=col, lw=1, linestyles=":")
    for mg in (0.05, 0.10, 0.15, 0.20):
        ax.axhline(-mg, color=INK2, lw=0.6, ls="--" if mg == 0.10 else ":")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(4))
    ax.set_xticklabels(WINDOWS[:4])
    ax.set_xlabel("Observed portion of video")
    ax.set_ylabel("r(window) − r(full video)")
    ax.legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    save_figure(fig, "figS4_noninferiority", nm)

    # Fig. S4: uncertainty decomposition
    ud = REV["uncertainty_decomposition"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, dn in zip(axs, ("EYE", "MM")):
        q = ud[(ud["dataset"] == dn) & (ud["scheme"] == "T3")].set_index("window").reindex(WINDOWS)
        for j, (lo_, hi_, col, lab) in enumerate((("learner_lo", "learner_hi", COL_EYE_LIGHT, "learners resampled"),
                                                  ("video_lo", "video_hi", COL_HR, "videos resampled"),
                                                  ("two_way_lo", "two_way_hi", COL_EEG, "learners × videos"))):
            ax.bar(x + (j - 1) * 0.25, q[hi_] - q[lo_], 0.23, color=col, label=lab)
        _wx(ax)
        ax.set_title({"EYE": "a  Eye model", "MM": "b  All-modality model"}[dn], fontsize=9, loc="left")
    axs[0].set_ylabel("Width of 95% bootstrap interval of r")
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    save_figure(fig, "figS6_uncertainty_decomposition", ud)


def _rbox(ax, x, y, w, h, fc, ec=INK2, lw=0.8, rs=0.08):
    ax.add_patch(matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.02,rounding_size={rs}",
                                                   fc=fc, ec=ec, lw=lw))


def _grid(ax, M, title=None, xlabel="Stimuli", ylabel="Learners"):
    """Learner x stimulus grid: 0 training, 1 test, 2 not used in this fold."""
    cm = matplotlib.colors.ListedColormap(["#cfe0f6", COL_TEST, "#efeeea"])
    ax.imshow(M, cmap=cm, vmin=0, vmax=2, aspect="auto")
    ax.set_xticks(np.arange(-0.5, M.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-0.5, M.shape[0], 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel(xlabel, fontsize=7, labelpad=2)
    ax.set_ylabel(ylabel, fontsize=7, labelpad=2)
    if title:
        ax.set_title(title, fontsize=8)


def _scheme_grid(kind, nL=8, nS=6):
    M = np.zeros((nL, nS), int)
    if kind == "random":
        rng = np.random.default_rng(3)
        M[np.unravel_index(rng.choice(nL * nS, 6, replace=False), M.shape)] = 1
    elif kind == "learner":
        M[:2] = 1
    elif kind == "stimulus":
        M[:, 2] = 1
    else:
        M[:2] = 2
        M[:, 2] = 2
        M[:2, 2] = 1
    return M


def make_main_figures(D, res, REV):
    """Figs. 1-3, 5 and 6 (Fig. 4 is drawn in make_figures_extended) and supplementary figures."""
    log("Section 13c: main figures")
    x = np.arange(len(WINDOWS))
    ud = REV["uncertainty_decomposition"]
    rcv, rmod = REV["reference_viewer_curve"], REV["reference_viewer_model"]

    # Fig. 1: the validation pipeline (schematic, illustrative values; 174 x 58 mm).
    # Panel titles and mini-graphics only; the explanations are in the caption.
    FW, FH = FIG_W, 2.3
    fig = plt.figure(figsize=(FW, FH))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.set_xlim(0, FW)
    ax.set_ylim(0, FH)
    fcs = ["#eef3fb", "#e8f4ee", "#f4f2ee", "#f1eefb"]
    titles = ["Within-stimulus\nestimand", "Joint\nhold-out", "Resample both\nfactors", "Reference\nviewers"]
    GAP = 0.17
    PW = (FW - 0.1 - 3 * GAP) / 4
    x0s = [0.05 + i * (PW + GAP) for i in range(4)]
    for i, (x0, title) in enumerate(zip(x0s, titles)):
        _rbox(ax, x0, 0.03, PW, FH - 0.07, fcs[i], rs=0.05)
        ax.add_patch(plt.Circle((x0 + 0.17, FH - 0.27), 0.11, color=INK, zorder=3))
        ax.text(x0 + 0.17, FH - 0.27, str(i + 1), color="white", ha="center", va="center", fontsize=8.5,
                fontweight="bold", zorder=4)
        ax.text(x0 + 0.34, FH - 0.27, title, ha="left", va="center", fontsize=9, fontweight="bold", color=INK,
                linespacing=1.1)
        if i < 3:
            ax.annotate("", (x0 + PW + GAP - 0.01, 1.05), (x0 + PW + 0.01, 1.05),
                        arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9, mutation_scale=8))
    box = lambda x0, l, b, w, h: fig.add_axes([(x0 + l) / FW, b / FH, w / FW, h / FH])
    a1 = box(x0s[0], 0.25, 0.38, PW - 0.35, 1.28)
    rng = np.random.default_rng(5)
    for k, (col, off) in enumerate(((C1_, 0.75), (C3_, 0.5), (C4_, 0.28))):
        p_ = rng.normal(size=8)
        y_ = off + 0.07 * (0.6 * p_ + 0.8 * rng.normal(size=8))
        a1.scatter(p_, y_, s=7, color=col, zorder=3, lw=0)
        b_ = np.polyfit(p_, y_, 1)
        xx_ = np.array([p_.min(), p_.max()])
        a1.plot(xx_, np.polyval(b_, xx_), color=col, lw=1.1)
        a1.text(2.6, off, "ABC"[k], color=col, fontsize=8, va="center", fontweight="bold")
    a1.set_xlim(-2.6, 3.3)
    a1.set_xlabel("Prediction", labelpad=2)
    a1.set_ylabel("Score", labelpad=2)
    a1.set_xticks([])
    a1.set_yticks([])
    a1.grid(False)
    a2 = box(x0s[1], 0.25, 0.62, PW - 0.42, 1.0)
    _grid(a2, _scheme_grid("joint", nL=7, nS=6))
    a2.xaxis.label.set_fontsize(FS_LABEL)
    a2.yaxis.label.set_fontsize(FS_LABEL)
    for k, (lab, col) in enumerate((("train", "#cfe0f6"), ("test", COL_TEST), ("unused", "#efeeea"))):
        xs = x0s[1] + 0.1 + k * 0.48
        ax.add_patch(matplotlib.patches.Rectangle((xs, 0.13), 0.09, 0.09, fc=col, ec=INK2, lw=0.4))
        ax.text(xs + 0.12, 0.175, lab, fontsize=FS_LEGEND, va="center", color=INK2)
    a3 = box(x0s[2], 0.08, 0.38, PW - 0.16, 1.3)
    for k, (lab, hw, col) in enumerate((("learners", 0.10, COL_EYE_LIGHT), ("learners × stimuli", 0.16, COL_EYE),
                                        ("new stimulus (PI)", 0.30, INK))):
        a3.plot([0.35 - hw, 0.35 + hw], [k, k], color=col, lw=2.6, solid_capstyle="butt")
        a3.plot([0.35], [k], "o", color="white", mec=col, mew=1.1, ms=4.5)
        a3.text(0.35, k - 0.2, lab, ha="center", va="bottom", fontsize=FS_LEGEND, color=INK2)
    a3.set_xlim(-0.02, 0.72)
    a3.set_ylim(2.35, -0.75)
    a3.set_yticks([])
    a3.set_xticks([])
    a3.grid(False)
    a3.set_xlabel("Accuracy (r)", labelpad=2)
    a3.spines["left"].set_visible(False)
    a4 = box(x0s[3], 0.25, 0.38, PW - 0.35, 1.28)
    mm_ = np.array([1, 2, 3, 5, 8, 12, 20])
    rr_ = 0.42 - 0.3 / mm_ ** 0.8
    a4.plot(mm_, rr_, "o-", color=COL_EYE, ms=2.8, lw=1.1)
    a4.axhline(0.33, color=INK2, ls=":", lw=1)
    a4.text(20, 0.315, "reference-\nfree", fontsize=FS_LEGEND, ha="right", va="top", color=INK2, linespacing=1.0)
    be = float(np.interp(0.33, rr_, mm_))
    a4.axvline(be, color=INK, ls="--", lw=0.8)
    a4.text(be * 0.9, 0.12, "break-\neven", fontsize=FS_LEGEND, color=INK, ha="right", va="bottom", linespacing=1.0)
    a4.set_xscale("log")
    a4.set_xticks([1, 3, 10])
    a4.set_xticklabels(["1", "3", "10"])
    a4.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a4.set_yticks([])
    a4.set_ylim(0.1, 0.48)
    a4.set_xlabel("Other viewers", labelpad=1)
    a4.set_ylabel("Accuracy", labelpad=2)
    save_figure(fig, "fig1_validation_pipeline")

    # Fig. 2: leakage simulation, bias across design factors and interval coverage
    # (174 x 140 mm; one shared legend above the panels; panel f has the conditions on the y-axis)
    ls_, cov = REV["leakage_simulation_summary"], REV["leakage_simulation_coverage"]
    SC = {"Random rows": INK2, "Learner-only hold-out": COL_EEG, "Stimulus-only hold-out": COL_HR,
          "Learner x stimulus hold-out": COL_EYE}
    SC_LAB = {"Random rows": "random rows", "Learner-only hold-out": "learner-only",
              "Stimulus-only hold-out": "stimulus-only", "Learner x stimulus hold-out": "joint (learner × stimulus)"}
    FW, FH = FIG_W, 5.5
    fig = plt.figure(figsize=(FW, FH))
    ax_in = lambda l, b, w, h: fig.add_axes([l / FW, b / FH, w / FW, h / FH])
    kinds = [("random", "Random rows", INK2), ("learner", "Learner-only", COL_EEG),
             ("stimulus", "Stimulus-only", COL_HR), ("joint", "Joint", COL_EYE)]
    for k, (kind, t, col) in enumerate(kinds):
        r_, c_ = divmod(k, 2)
        ag = ax_in(0.3 + c_ * 1.05, 3.75 - r_ * 0.95, 0.88, 0.6)
        _grid(ag, _scheme_grid(kind), xlabel="Stimuli" if r_ else "", ylabel="" if c_ else "Learners")
        ag.set_title(t, fontsize=FS_LEGEND, color=col, pad=2)
    fig.text(0.02 / FW, 4.86 / FH, "a  One test fold of each scheme", fontsize=FS_TITLE, va="bottom")

    def bias_panel(axp, levels, xlabels, title, algo="gbm"):
        for j, (lab, col) in enumerate(SC.items()):
            q = ls_[(ls_["algorithm"] == algo) & (ls_["scheme"] == lab)]
            vals = []
            for lev, fac in levels:
                h_ = q[(q["factor"] == fac) & (q["level"] == lev)]
                vals.append(h_.iloc[0] if len(h_) else None)
            yv = np.array([v["mean_bias"] if v is not None else np.nan for v in vals])
            lo_ = np.array([v["bias_lo"] if v is not None else np.nan for v in vals])
            hi_ = np.array([v["bias_hi"] if v is not None else np.nan for v in vals])
            xx = np.arange(len(levels)) + (j - 1.5) * 0.07
            axp.errorbar(xx, yv, yerr=[yv - lo_, hi_ - yv], fmt="o-", color=col, ms=3, lw=1, elinewidth=0.8,
                         capsize=1.5, label=SC_LAB[lab])
        axp.axhline(0, color=INK2, lw=0.7)
        axp.set_xticks(range(len(levels)))
        axp.set_xticklabels(xlabels)
        axp.set_title(title, loc="left")
    axb = ax_in(2.82, 3.0, 1.75, 1.62)
    for j, (lab, col) in enumerate(SC.items()):
        for mdl, mfc, dx in (("gbm", col, -0.045), ("ridge", "white", 0.045)):
            q = ls_[(ls_["scheme"] == lab) & (ls_["algorithm"] == mdl) & (ls_["factor"] == "source")]
            q = q.set_index("level").reindex(["learner-specific effects", "stimulus-specific effects", "both"])
            xx = np.arange(3) + (j - 1.5) * 0.17 + dx
            axb.errorbar(xx, q["mean_bias"], yerr=[q["mean_bias"] - q["bias_lo"], q["bias_hi"] - q["mean_bias"]],
                         fmt="o", mfc=mfc, mec=col, color=col, ms=3, lw=0.8, mew=0.8)
    axb.axhline(0, color=INK2, lw=0.7)
    axb.set_xticks(range(3))
    axb.set_xticklabels(["learner\neffects", "stimulus\neffects", "both"])
    axb.set_ylabel("Bias of r")
    axb.set_title("b  Source of dependence", loc="left")
    axc = ax_in(4.98, 3.0, 1.75, 1.62)
    bias_panel(axc, [("5", "n_stimuli"), ("both", "source"), ("20", "n_stimuli"), ("40", "n_stimuli")],
               ["5", "10", "20", "40"], "c  Number of stimuli")
    axc.set_xlabel("Stimuli")
    axd = ax_in(0.5, 0.62, 1.42, 1.62)
    bias_panel(axd, [("0.1", "fp_noise"), ("both", "source"), ("1", "fp_noise"), ("3", "fp_noise")],
               ["0.1\nhigh", "0.3", "1", "3\nlow"], "d  Identifiability")
    axd.set_xlabel("Fingerprint noise (SD)")
    axd.set_ylabel("Bias of r")
    axe = ax_in(2.32, 0.62, 1.42, 1.62)
    bias_panel(axe, [("0", "beta"), ("0.3", "beta"), ("both", "source"), ("1", "beta")],
               ["0", "0.3", "0.6", "1"], "e  Signal strength")
    axe.set_xlabel("Slope of generalizable\nfeature (β)")
    axf = ax_in(5.1, 0.62, 1.63, 1.62)
    order = [("source", "both", "base"), ("n_stimuli", "5", "5 stimuli"), ("n_stimuli", "20", "20 stimuli"),
             ("n_stimuli", "40", "40 stimuli"), ("fp_noise", "0.1", "identifiability high"),
             ("fp_noise", "3", "identifiability low"), ("beta", "0", "β = 0"), ("beta", "1", "β = 1"),
             ("source", "learner-specific effects", "learner effects only"),
             ("source", "stimulus-specific effects", "stimulus effects only")]
    cg = cov[cov["algorithm"] == "gbm"]
    cov_handles = []
    for j, (colname, lab, col, mk, mfc) in enumerate((
            ("coverage_learner_ci", "learner CI", COL_EYE_LIGHT, "o", COL_EYE_LIGHT),
            ("coverage_two_way_ci", "two-way CI", COL_EYE, "s", COL_EYE),
            ("coverage_two_way_ci_fold", "two-way CI, fold-sized truth", COL_EYE, "s", "white"),
            ("coverage_prediction_interval", "prediction interval", INK, "D", INK))):
        xv = [cg[(cg["factor"] == f_) & (cg["level"] == l_)][colname].iloc[0] for f_, l_, _ in order]
        h, = axf.plot(xv, np.arange(len(order)) + (j - 1.5) * 0.17, mk, color=col, mfc=mfc, ms=3, mew=0.8,
                      label=lab)
        cov_handles.append(h)
    axf.axvline(0.95, color=INK2, lw=0.7, ls="--")
    axf.set_xlim(0.45, 1.0)
    axf.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    axf.set_xticklabels([".5", "", ".7", "", ".9", ""])
    axf.set_yticks(range(len(order)))
    axf.set_yticklabels([o[2] for o in order])
    axf.set_ylim(len(order) - 0.5, -0.5)
    axf.set_xlabel("Coverage (nominal .95)")
    axf.set_title("f  Interval coverage", loc="left")
    sch_handles = [matplotlib.lines.Line2D([], [], color=col, marker="o", ms=3, lw=1, label=SC_LAB[lab])
                   for lab, col in SC.items()]
    fig.legend(handles=sch_handles, loc="upper left", bbox_to_anchor=(0.02, 1.0), ncol=2, title="Scheme (a–e)",
               alignment="left", columnspacing=1.2, handlelength=1.6, borderaxespad=0.2)
    fig.legend(handles=cov_handles, loc="upper left", bbox_to_anchor=(0.52, 1.0), ncol=2, title="Interval (f)",
               alignment="left", columnspacing=1.2, handlelength=1.2, borderaxespad=0.2)
    save_figure(fig, "fig2_leakage_simulation", pd.concat([ls_, cov]))

    # Fig. 3: prediction over observation time and attenuation-expected accuracy
    fig, axs = plt.subplots(1, 2, figsize=(FIG_W, 2.7))
    ax = axs[0]
    curves = [("EYE", "Eye", COL_EYE, "Eye (Exp 1+3+4)"), ("MM", "Eye", COL_EYE_LIGHT, "Eye (Exp 3+4)"),
              ("MM", "EEG", COL_EEG, "EEG (Exp 3+4)"), ("MM", "HR", COL_HR, "Heart rate (Exp 3+4)"),
              ("MM", "All (Eye+EEG+HR)", COL_MM, "Eye+EEG+HR (Exp 3+4)")]
    src = []
    for j, (dn, f, col, lab) in enumerate(curves):
        g = res[(res["dataset"] == dn) & (res["features"] == f) & (res["scheme"] == "T3") & (res["model"] == "ridge")
                & (res["mode"] == "dg")].set_index("window").reindex(WINDOWS)
        if (dn, f) in (("EYE", "Eye"), ("MM", "All (Eye+EEG+HR)")):
            ax.fill_between(x, g["r_lo2"], g["r_hi2"], color=col, alpha=0.1, lw=0)
        ax.plot(x + (j - 2) * 0.04, g["r"], color=col, marker="o", ms=3, label=lab)
        src.append(g.reset_index().assign(panel="a", series=lab))
    ax.axhline(0, color=INK2, lw=0.7)
    _wx(ax)
    ax.set_ylabel("Within-video r")
    ax.set_title("a  Accuracy by observation time", loc="left")
    handles_a = ax.get_legend_handles_labels()
    ax = axs[1]
    at = REV["attenuation_by_reliability"]
    for k_, (dn, col, lab) in enumerate((("EYE", COL_EYE, "Eye (Exp 1+3+4)"), ("MM", COL_MM, "Eye+EEG+HR (Exp 3+4)"))):
        q = at[at["dataset"] == dn].set_index("window").reindex(WINDOWS)
        ax.errorbar(x - 0.13 + 0.08 * k_, q["r_observed_T3"], yerr=[q["r_observed_T3"] - q["r_observed_lo2"],
                    q["r_observed_hi2"] - q["r_observed_T3"]], fmt="o", color=col, ms=3, lw=0.8, capsize=1.5)
        ax.plot(x + 0.05 + 0.08 * k_, q["r_expected_from_reliability"], "D--", mfc="white", mec=col, color=col,
                ms=3, lw=0.9, mew=0.8)
        src.append(q.reset_index().assign(panel="b", series=lab))
        if dn == "EYE":                                   # direct labels instead of a legend
            ye = q["r_expected_from_reliability"].iloc[0]
            ax.annotate("expected from\nreliability (dashed)", (0.05, ye), (0.35, 0.8), fontsize=FS_LEGEND,
                        color=INK2, va="bottom", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
            ax.annotate("observed", (-0.13, q["r_observed_lo2"].iloc[0]), (0.25, -0.17), fontsize=FS_LEGEND,
                        color=INK2, va="bottom", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
    ax.axhline(0, color=INK2, lw=0.7)
    _wx(ax)
    ax.set_ylim(-0.2, 1.0)
    ax.set_ylabel("Within-video r")
    ax.set_title("b  Observed vs expected (reliability)", loc="left")
    fig.legend(*handles_a, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, columnspacing=1.2,
               handlelength=1.6)
    fig.tight_layout()
    save_figure(fig, "fig3_early_prediction", pd.concat(src, ignore_index=True))

    # Fig. S3: reliability of predictors and feature groups by observation time
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    rs = REV["feature_reliability_by_window_summary"]
    for dn, col, lab in (("EYE", COL_EYE, "eye model prediction"), ("MM", COL_MM, "all-modality model prediction")):
        q = at[at["dataset"] == dn].set_index("window").reindex(WINDOWS)
        ax.errorbar(x, q["composite_reliability"], yerr=[q["composite_reliability"] - q["composite_reliability_lo"],
                    q["composite_reliability_hi"] - q["composite_reliability"]], color=col, marker="o", ms=4.5,
                    lw=2, capsize=2, label=lab)
    for dn, grp, col, lab in (("EYE", "synchrony", COL_EYE_LIGHT, "eye synchrony features"),
                              ("EYE", "oculomotor/pupil", C_GREY, "oculomotor/pupil features"),
                              ("MM", "synchrony", COL_EEG, "EEG synchrony features"),
                              ("MM", "EEG spectral", COL_MM_LIGHT, "EEG spectral features")):
        q = rs[(rs["dataset"] == dn) & (rs["group"] == grp)]
        ax.plot(x, q[WINDOWS].values[0], color=col, ls="--", lw=1.1, marker=".", label=f"median, {lab}")
    ax.set_ylim(0, 1)
    _wx(ax)
    ax.set_ylabel("Split-half reliability (corrected)")
    ax.legend(fontsize=6.5, loc="lower right")
    fig.tight_layout()
    save_figure(fig, "figS5_reliability", pd.concat([at.assign(panel="model"), rs.assign(panel="groups")]))

    # Fig. 5: reference-viewer dose-response (both mechanisms; first 15 s and full video)
    fig, axs = plt.subplots(2, 2, figsize=(FIG_W, 5.6), sharey=True)
    src = []
    MECH = (("both", "-", "both roles"), ("synchrony only", "--", "synchrony only"),
            ("normalization only", ":", "normalization only"))
    PAN = (("EYE", "15s", COL_EYE, "a  Eye model, first 15 s"), ("EYE", "100%", COL_EYE, "b  Eye model, full video"),
           ("MM", "15s", COL_MM, "c  All-modality model, first 15 s"),
           ("MM", "100%", COL_MM, "d  All-modality model, full video"))
    for ax, (dn, win, col, ttl) in zip(axs.ravel(), PAN):
        for mech, ls, lab in MECH:
            g = rcv[(rcv["dataset"] == dn) & (rcv["window"] == win) & (rcv["mechanism"] == mech)
                    & ~rcv["all_available"]].sort_values("reference_viewers")
            if not len(g):
                continue
            if mech == "both":
                ax.fill_between(g["reference_viewers"], g["r_lo2"], g["r_hi2"], color=col, alpha=0.12, lw=0)
            ax.plot(g["reference_viewers"], g["r"], ls=ls, marker="o", ms=3 if mech == "both" else 2.2, color=col,
                    lw=1.3 if mech == "both" else 0.9)
            src.append(g.assign(panel=f"{dn} {win}"))
        fm = rmod[(rmod["dataset"] == dn) & (rmod["window"] == win) & (rmod["mechanism"] == "both")].iloc[0]
        ga = rcv[(rcv["dataset"] == dn) & (rcv["window"] == win) & rcv["all_available"]
                 & (rcv["mechanism"] == "both")].iloc[0]
        ax.errorbar([30], [ga["r"]], yerr=[[ga["r"] - ga["r_lo2"]], [ga["r_hi2"] - ga["r"]]], marker="*", ms=7,
                    color=col, ls="none", capsize=1.5, lw=0.9)
        if np.isfinite(fm["r_archived_other_cohort_references"]):
            ax.errorbar([40], [fm["r_archived_other_cohort_references"]],
                        yerr=[[fm["r_archived_other_cohort_references"] - fm["r_archived_lo2"]],
                              [fm["r_archived_hi2"] - fm["r_archived_other_cohort_references"]]],
                        marker="D", mfc="white", mec=col, color=col, ms=4, ls="none", capsize=1.5, lw=0.9)
        rf = fm["r_reference_free"]
        ax.axhline(rf, color=INK2, ls=(0, (1, 2)), lw=1.2)
        if win == "100%":
            ax.text(2.6, rf + (-0.025 if dn == "EYE" else 0.025), f"reference-free\n(r = {fr2(rf)})",
                    fontsize=FS_TICK, color=INK2, va="top" if dn == "EYE" else "bottom", linespacing=1.0)
        else:                                            # early window: label to the right, below the line
            ax.text(11.5 if dn == "EYE" else 4.3, rf - 0.025, f"reference-free\n(r = {fr2(rf)})",
                    fontsize=FS_TICK, color=INK2,
                    va="top", linespacing=1.0)
        for key, lab_ in (("m_break_even", "break-even"), ("m_90pct_gain", "90% of gain")):
            mv = fm[key]
            if np.isfinite(mv) and mv <= 22:
                ax.axvline(mv, color=INK, ls="--" if key == "m_break_even" else "-.", lw=0.8)
                txt = f"≤ {min(REF_SIZES)}" if mv <= min(REF_SIZES) + 1e-9 else f"≈ {mv:.0f}"
                ax.text(mv * 1.06, -0.3, f"{lab_}\n{txt}", fontsize=FS_TICK, color=INK, va="bottom",
                        linespacing=1.0)
        ax.axhline(0, color=INK2, lw=0.7)
        ax.set_xscale("log")
        ax.set_xlim(1.7, 50)
        ax.set_xticks([2, 3, 5, 8, 10, 15, 20, 30, 40])
        ax.set_xticklabels(["2", "3", "5", "8", "10", "15", "20", "all", "arch."])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(ttl, loc="left")
        ax.set_ylim(-0.32, 0.7)                          # room below zero for the break-even notes
    for ax in axs[1]:
        ax.set_xlabel("Other viewers of the same video (N)")
    for ax in axs[:, 0]:
        ax.set_ylabel("Within-video r")
    L2 = matplotlib.lines.Line2D
    hl = [L2([], [], color=INK2, lw=1.3, marker="o", ms=3, label="N viewers for both roles"),
          L2([], [], color=INK2, lw=0.9, ls="--", marker="o", ms=2.2, label="N for synchrony only"),
          L2([], [], color=INK2, lw=0.9, ls=":", marker="o", ms=2.2, label="N for normalization only"),
          L2([], [], color=INK2, marker="*", ms=7, ls="none", label="all available viewers"),
          L2([], [], color=INK2, marker="D", mfc="white", ms=4, ls="none", label="archived (other cohorts)"),
          L2([], [], color=INK2, lw=1.2, ls=(0, (1, 2)), label="reference-free features")]
    fig.legend(handles=hl, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, columnspacing=1.2,
               handlelength=2.0)
    fig.tight_layout()
    save_figure(fig, "fig5_reference_viewers", pd.concat(src, ignore_index=True))

    # Decision example with explicit costs (Experiment 1)
    de, dec = REV["decision_example"], REV["decision_example_curve"]
    order = ["Review all learners", "Review no one", "Pre-video knowledge test", "Eye tracking, first 15 s",
             "Eye tracking, full video", "Pre-test + eye tracking, full video"]
    scol = {"Review all learners": C_GREY, "Review no one": INK2, "Pre-video knowledge test": COL_HR,
            "Eye tracking, first 15 s": COL_EYE_LIGHT, "Eye tracking, full video": COL_EYE,
            "Pre-test + eye tracking, full video": COL_EEG}
    d_ = de.set_index("strategy").reindex(order)
    pt0 = d_["threshold"].iloc[0]
    FH = 4.7
    fig = plt.figure(figsize=(FIG_W, FH))
    ax_in = lambda l, b, w, h: fig.add_axes([l / FIG_W, b / FH, w / FIG_W, h / FH])
    axs = [ax_in(2.15, 3.0, 2.1, 1.45), ax_in(4.5, 3.0, 2.25, 1.45), ax_in(0.55, 0.65, 2.6, 1.6)]
    ax = axs[0]
    yy = np.arange(len(order))
    ax.errorbar(100 * d_["net_benefit"], yy, xerr=[100 * (d_["net_benefit"] - d_["net_benefit_lo"]),
                100 * (d_["net_benefit_hi"] - d_["net_benefit"])], fmt="none", ecolor=INK2, lw=1, capsize=2)
    ax.scatter(100 * d_["net_benefit"], yy, c=[scol[o] for o in order], s=18, zorder=3)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(yy)
    ax.set_yticklabels(order)
    ax.invert_yaxis()
    ax.set_xlabel("Net benefit per 100 learners")
    ax.set_title(f"a  Net benefit (threshold {fr2(pt0)})", loc="left")
    ax = axs[1]
    left = np.zeros(len(order))
    for col_, lab, c in (("at_risk_reached_per_100", "at-risk, reviewed", COL_MM),
                         ("unnecessary_reviews_per_100", "not at risk, reviewed", "#d9d7d1"),
                         ("at_risk_missed_per_100", "at-risk, missed", COL_EEG)):
        ax.barh(yy, d_[col_], left=left, color=c, label=lab, height=0.6)
        left += d_[col_].values
    ax.set_yticks(yy)
    ax.set_yticklabels([])
    ax.invert_yaxis()
    ax.set_xlabel("Learners per 100")
    ax.set_title("b  Consequences", loc="left")
    leg_b = ax.get_legend_handles_labels()
    ax = axs[2]
    for o in order:
        q = dec[dec["strategy"] == o]
        ax.plot(q["threshold"], 100 * q["net_benefit"], color=scol[o], lw=1.6 if "Review" not in o else 1.1,
                ls="--" if o == "Review all learners" else "-", label=o)
    ax.axvline(pt0, color=INK, ls=":", lw=1)
    ax.axvspan(1 / (1 + 6), 1 / (1 + 2), color=C_GREY, alpha=0.12, lw=0)
    ax.set_ylim(-8, 30)
    ax.text(pt0 + 0.005, 29, "scenario", fontsize=FS_LEGEND, va="top")
    ax.set_xlabel("Risk threshold (shaded: cost ratios 2 to 6)")
    ax.set_ylabel("Net benefit per 100")
    ax.set_title("c  Sensitivity to the cost ratio", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.08, 1.02), title="Strategy (a, c)", alignment="left")
    fig.legend(*leg_b, loc="upper left", bbox_to_anchor=(4.95 / FIG_W, 0.95 / FH), title="Learners (b)",
               alignment="left")
    save_figure(fig, "figS13_decision_example", de)

    # Fig. 6: precision nomogram for future validation studies
    req = REV["precision_requirements"]
    fig, axs = plt.subplots(1, 2, figsize=(FIG_W, 2.9))
    ax = axs[0]
    u_ = ud[(ud["dataset"] == "EYE") & (ud["scheme"] == "T3") & (ud["window"] == "100%")].iloc[0]
    nL0, nV0, z0 = u_["n_learners"], u_["n_videos"], np.arctanh(u_["r"])
    vl, vv = u_["z_se_learner"] ** 2, u_["z_se_video"] ** 2
    LL, VV = np.meshgrid(np.geomspace(20, 1000, 200), np.geomspace(5, 200, 200))
    se = np.sqrt(vl * nL0 / LL + vv * nV0 / VV)
    HW = (np.tanh(z0 + 1.96 * se) - np.tanh(z0 - 1.96 * se)) / 2
    lev = [0.05, 0.075, 0.10, 0.15, 0.20, 0.30]
    ax.set_xscale("log")                                 # set before clabel so the label gaps fall on the lines
    ax.set_yscale("log")
    ax.set_xlim(5, 200)
    ax.set_ylim(20, 1000)
    cs = ax.contour(VV, LL, HW, levels=lev, colors=[INK2] * len(lev), linewidths=[0.6, 0.6, 1.6, 0.6, 0.6, 0.6])
    ax.clabel(cs, fmt=lambda v_: "±" + (f"{v_:.3f}" if abs(v_ - 0.075) < 1e-9 else f"{v_:.2f}").replace("0.", "."),
              fontsize=8, inline=True, inline_spacing=2)
    ax.contourf(VV, LL, HW, levels=[0, 0.10], colors=[COL_MM], alpha=0.12)
    ax.plot([nV0], [nL0], "*", ms=8, color=INK)
    ax.annotate(f"this study\n({int(nL0)} learners,\n{int(nV0)} videos)", (nV0, nL0), (nV0 * 1.3, 24),
                fontsize=FS_LEGEND, va="bottom", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([5, 10, 20, 40, 80, 160])
    ax.set_xticklabels(["5", "10", "20", "40", "80", "160"])
    ax.set_yticks([20, 50, 100, 200, 500, 1000])
    ax.set_yticklabels(["20", "50", "100", "200", "500", "1000"])
    for a_ in (ax.xaxis, ax.yaxis):
        a_.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Videos (stimuli)")
    ax.set_ylabel("Learners")
    ax.set_title("a  Expected 95% CI half-width", loc="left")
    ax = axs[1]
    for h, col in ((0.05, COL_EEG), (0.10, COL_MM), (0.15, COL_EYE)):
        q = req[(req["dataset"] == "EYE") & (req["target_halfwidth_r"] == h)].sort_values("n_videos")
        fin = np.isfinite(q["learners_required"])
        ax.plot(q["n_videos"][fin], q["learners_required"][fin], "o-", color=col, ms=3, lw=1.1, label=f"±{fr2(h)}")
        mv = q["min_videos_any_n_learners"].iloc[0]
        ax.axvline(mv, color=col, ls=":", lw=0.9)
        ax.text(mv * 0.94, 4700, f"≥ {mv:.0f} videos", color=col, fontsize=FS_LEGEND, va="top", ha="right",
                rotation=90)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(20, 5000)
    ax.set_xticks([5, 10, 20, 40, 80, 160])
    ax.set_xticklabels(["5", "10", "20", "40", "80", "160"])
    ax.set_yticks([20, 50, 100, 200, 500, 1000, 2000, 5000])
    ax.set_yticklabels(["20", "50", "100", "200", "500", "1000", "2000", "5000"])
    for a_ in (ax.xaxis, ax.yaxis):
        a_.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Videos (stimuli)")
    ax.set_ylabel("Learners required")
    ax.set_title("b  Learners for a target precision", loc="left")
    ax.legend(title="half-width", loc="upper right", borderaxespad=0.2)
    fig.tight_layout()
    save_figure(fig, "fig6_precision_planning", req)

    # Absolute vs relative estimand
    ab = pd.read_csv(os.path.join(TAB, "absolute_score_estimand.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(FIG_W, 2.8), sharey=True)
    src = []
    for ax, dn in zip(axs, ("EYE", "MM")):
        f = "Eye" if dn == "EYE" else "All (Eye+EEG+HR)"
        items = []
        for sch in ("T1", "T3"):
            a_ = ab[(ab["dataset"] == dn) & (ab["scheme"] == sch) & (ab["window"] == "100%")].iloc[0]
            rr = res[(res["dataset"] == dn) & (res["features"] == f) & (res["scheme"] == sch) & (res["model"] == "ridge")
                     & (res["mode"] == "dg") & (res["window"] == "100%")]["r"].iloc[0]
            items += [(sch, "absolute: condition mean", a_["R2_condition_mean"], "#d9d7d1"),
                      (sch, "absolute: video x condition mean", a_["R2_video_x_condition_mean"], C_GREY),
                      (sch, "absolute: condition mean + physiology", a_["R2_condition_plus_physiology"], COL_HR),
                      (sch, "relative: within-video r²", rr ** 2, COL_EYE)]
        labs_ = list(dict.fromkeys(i[1] for i in items))
        for j, lab in enumerate(labs_):
            v = [i[2] for i in items if i[1] == lab]
            ax.bar(np.arange(2) + (j - 1.5) * 0.2, v, 0.18, color=[i[3] for i in items if i[1] == lab][0], label=lab)
            src += [{"panel": dn, "scheme": s_, "quantity": lab, "value": vv_} for s_, vv_ in zip(("T1", "T3"), v)]
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["New learners", "New learners\n+ videos"])
        ax.set_title({"EYE": "a  Eye model, full video", "MM": "b  All-modality model, full video"}[dn], fontsize=9,
                     loc="left")
        ax.text(1 - 0.1, 0.005, "n/a", fontsize=FS_LEGEND, color=INK2, ha="center", va="bottom")
    axs[0].set_ylabel("Variance explained (R² or r²)")
    fig.legend(*axs[0].get_legend_handles_labels(), ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout()
    save_figure(fig, "figS1_estimands", pd.DataFrame(src))


def f2s(v):
    """Supplement number style (APA): two decimals, no leading zero, true minus sign."""
    return "—" if v is None or not np.isfinite(v) else num_apa(v)


WLAB = {"15s": "15 s"}                    # window labels in printed tables
SIM_FACTORS = ["baseline", "source", "n_stimuli", "fp_noise", "beta"]


def _sim_order(fac, lev, mdl):
    """Simulation conditions ordered by factor and level; the baseline condition first."""
    f_ = "baseline" if (fac, lev) == ("source", "both") else fac
    try:
        lv = float(lev)
    except ValueError:
        lv = {"learner-specific effects": 0, "stimulus-specific effects": 1, "both": 2}.get(lev, 9)
    return (SIM_FACTORS.index(f_), lv, mdl != "gbm")


def _sim_label(fac, lev):
    if (fac, lev) == ("source", "both"):
        return {"Factor varied": "baseline", "Level": "10 stimuli, noise SD 0.3, β = 0.6, both sources"}
    return {"Factor varied": {"source": "source of dependence", "n_stimuli": "number of stimuli",
                              "fp_noise": "fingerprint noise SD", "beta": "signal slope (β)"}[fac],
            "Level": {"learner-specific effects": "learner effects only",
                      "stimulus-specific effects": "stimulus effects only"}.get(lev, lev)}


def supplement_tables():
    """Compact, readable supplementary tables assembled from the full output tables (the full
    tables remain available as CSV files)."""
    rd = lambda n, d=TAB: pd.read_csv(os.path.join(d, n + ".csv"))
    cis = lambda a, lo, hi: f"{f2s(a)} [{f2s(lo)}, {f2s(hi)}]"
    COH = {"EYE": "Eye", "MM": "Multimodal"}
    # reliability: one wide table (features x windows) plus full-video variance share and validity
    fw, fr = rd("feature_reliability_by_window"), rd("feature_reliability")
    w = fw.pivot_table(index=["dataset", "group", "feature"], columns="window", values="spearman_brown",
                       aggfunc="first").reindex(columns=WINDOWS).reset_index()
    w = w.merge(fr[["dataset", "feature", "between_learner_variance_share", "r_with_relative_score_100"]],
                on=["dataset", "feature"], how="left").sort_values(["dataset", "group", "feature"])
    w.to_csv(os.path.join(TAB, "feature_reliability_wide.csv"), index=False)
    at, rs = rd("attenuation_by_reliability"), rd("feature_reliability_by_window_summary")
    rows = [{"dataset": r_["dataset"], "predictor": f"median, {r_['group']} features", **{w_: r_[w_] for w_ in WINDOWS}}
            for _, r_ in rs.iterrows()]
    for dn in ("EYE", "MM"):
        q = at[at["dataset"] == dn].set_index("window")
        rows.append({"dataset": dn, "predictor": "model prediction", **{w_: q.loc[w_, "composite_reliability"] for w_ in WINDOWS}})
        rows.append({"dataset": dn, "predictor": "observed r (new learners + videos)", **{w_: q.loc[w_, "r_observed_T3"] for w_ in WINDOWS}})
        rows.append({"dataset": dn, "predictor": "r expected from reliability", **{w_: q.loc[w_, "r_expected_from_reliability"] for w_ in WINDOWS}})
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "reliability_summary.csv"), index=False)
    # modalities, signal groups and model classes (new learners + videos)
    res = rd("results_repeated_cv")
    cnn = rd("results_cnn")
    mm = []
    feats_mm = ["Eye", "EEG", "HR", "All (Eye+EEG+HR)", "Synchrony only", "EEG synchrony", "EEG spectral"]
    FEAT = {"All (Eye+EEG+HR)": "Eye + EEG + HR", "Eye+EEG": "Eye + EEG"}
    for dn, f, mdl, mode in ([("EYE", "Eye", "ridge", "dg"), ("EYE", "Eye", "gbm", "dg"), ("EYE", "Eye", "cnn", None)]
                             + [("MM", f, "ridge", "dg") for f in feats_mm]
                             + [("MM", "All (Eye+EEG+HR)", "gbm", "dg"), ("MM", "Eye+EEG", "cnn", None)]):
        src = cnn if mdl == "cnn" else res[res["mode"] == mode]
        g = src[(src["dataset"] == dn) & (src["features"] == f) & (src["scheme"] == "T3")
                & (src["model"] == mdl)].set_index("window")
        if not len(g):
            continue
        mm.append({"Cohort": COH[dn], "Features": FEAT.get(f, f), "Algorithm": MODEL_LABEL.get(mdl, mdl),
                   "r 15 s [CI]": cis(*g.loc["15s", ["r", "r_lo2", "r_hi2"]]),
                   "r 100% [CI]": cis(*g.loc["100%", ["r", "r_lo2", "r_hi2"]])})
    pd.DataFrame(mm).to_csv(os.path.join(TAB, "modalities_models_main.csv"), index=False)
    # paired comparisons with the interval matching the scheme
    pc = rd("paired_comparisons")
    PCL = {"All (Eye+EEG+HR)": "Eye + EEG + HR",
           "Pre-session characteristics + current physiology": "Pre-session characteristics + physiology",
           "Reference-free eye (no other viewers)": "Reference-free eye",
           "Reference-free physiology (no other viewers)": "Reference-free physiology",
           "E1: domain test + current eye": "Domain test + eye (Exp 1)",
           "E1: pre-video domain test": "Pre-video domain test (Exp 1)", "E1: eye": "Eye (Exp 1)",
           "deployable": "Deployable", "reference dependence": "Reference dependence"}
    pcm = [{"Family": PCL[r_["family"]], "Cohort": COH[r_["dataset"]], "Model A": PCL.get(r_["model_a"], r_["model_a"]),
            "Model B": PCL.get(r_["model_b"], r_["model_b"]),
            "Scheme": VALUE_LABELS["scheme"].get(r_["scheme"], r_["scheme"]), "Window": WLAB.get(r_["window"], r_["window"]),
            "Δr [95 % CI]": cis(r_["delta_r"], r_["lo95_2"], r_["hi95_2"]) if np.isfinite(r_["lo95_2"])
            else cis(r_["delta_r"], r_["lo95"], r_["hi95"]),
            "Interval": "learner × video" if np.isfinite(r_["lo95_2"]) else "learner",
            "q": p_apa(r_["q_fdr_two_way"] if np.isfinite(r_["lo95_2"]) else r_["q_fdr"])} for _, r_ in pc.iterrows()
           if r_["family"] in ("deployable", "reference dependence")
           and (r_["scheme"] == "T3" or str(r_["model_a"]).startswith("E1:"))]       # other rows: CSV only
    pd.DataFrame(pcm).to_csv(os.path.join(TAB, "paired_comparisons_main.csv"), index=False)
    # cohort dependence and refitted sensitivity analyses
    cd = rd("cohort_dependence")
    cs_ = [{"Cohort": COH[r_["dataset"]], "Window": WLAB.get(r_["window"], r_["window"]),
            "Rows": f"Experiment {r_['experiment']} ({r_['condition']})",
            "Learners": int(r_["n_learners"]), "r new learners + videos [CI]": cis(r_["r_T3"], r_["r_T3_lo2"], r_["r_T3_hi2"]),
            "r cohort held out [CI]": cis(r_["r_T4_test_cohort"], r_["r_T4_lo"], r_["r_T4_hi"]),
            "Quiz KR-20": f2s(r_["quiz_KR20"])}
           for _, r_ in cd.iterrows()]
    for dn, f in (("EYE", "Eye [excl. Exp 1]"),):          # track-loss refits: one sentence in the text
        g = res[(res["dataset"] == dn) & (res["features"] == f) & (res["scheme"] == "T3") & (res["model"] == "ridge")
                & (res["mode"] == "dg")].set_index("window")
        for w_ in ("15s", "100%"):
            cs_.append({"Cohort": COH[dn], "Window": WLAB[w_] if w_ in WLAB else w_,
                        "Rows": "refitted " + f.split("[")[1].rstrip("]").replace("excl.", "excluding"),
                        "Learners": int(g.loc[w_, "n_learners"]), "r new learners + videos [CI]":
                        cis(*g.loc[w_, ["r", "r_lo2", "r_hi2"]]), "r cohort held out [CI]": "—",
                        "Quiz KR-20": "—"})
    pd.DataFrame(cs_).to_csv(os.path.join(TAB, "cohort_sensitivity_main.csv"), index=False)
    # results of the original 70/30 split (development sample and validation subset; static)
    pm, vs, wl = (rd("primary_permutation_tests", ORIGINAL_SPLIT), rd("validation_subset_and_exp5", ORIGINAL_SPLIT),
                  rd("validation_subset_within_learner_gaze_isc", ORIGINAL_SPLIT))
    rs0 = rd("results_repeated_cv", ORIGINAL_SPLIT)
    os_ = []
    for _, r_ in pm.iterrows():
        g = rs0[(rs0["dataset"] == r_["dataset"]) & (rs0["features"] == r_["features"]) & (rs0["scheme"] == "T3")
                & (rs0["window"] == r_["window"]) & (rs0["model"] == "ridge") & (rs0["mode"] == "dg")].iloc[0]
        os_.append({"Analysis": f"{r_['hypothesis']}: development sample (70%), new learners + videos",
                    "Cohort": COH[r_["dataset"]], "Window": WLAB.get(r_["window"], r_["window"]),
                    "Estimate [95 % CI]": cis(g["r"], g["r_lo2"], g["r_hi2"]),
                    "p (permutation; Holm)": f"{p_apa(r_['p_perm_one_sided'], True)}; {p_apa(r_['p_holm'], True)}"})
    for _, r_ in vs[(vs["scheme"].isin(["H1", "H3"])) & vs["window"].isin(["15s", "100%"])].iterrows():
        os_.append({"Analysis": "validation subset (30%), " + ("seen videos" if r_["scheme"] == "H1" else "new videos"),
                    "Cohort": COH[r_["dataset"]], "Window": WLAB.get(r_["window"], r_["window"]),
                    "Estimate [95 % CI]": cis(r_["r"], r_["r_lo"], r_["r_hi"]), "p (permutation; Holm)": p_apa(r_["p_perm"], True)})
    pd.DataFrame(os_).to_csv(os.path.join(TAB, "original_split_summary.csv"), index=False)
    # copy of the within-learner coefficients so that the main text can cite them
    wl.to_csv(os.path.join(TAB, "validation_subset_within_learner_gaze_isc.csv"), index=False)
    # simulation: bias as one row per condition and algorithm
    ls_ = rd("leakage_simulation_summary")
    lw = []
    for (fac, lev, mdl), g in ls_.groupby(["factor", "level", "algorithm"], sort=False):
        g = g.set_index("scheme")
        lw.append({"_k": _sim_order(fac, lev, mdl), **_sim_label(fac, lev),
                   "Algorithm": {"gbm": "Gradient boosting", "ridge": "Ridge"}[mdl],
                   "True r": f2s(g["mean_truth"].iloc[0]),
                   **{lab: cis(g.loc[lab, "mean_bias"], g.loc[lab, "bias_lo"], g.loc[lab, "bias_hi"])
                      for lab in LEAK_SCHEMES.values()}})
    pd.DataFrame(lw).sort_values("_k").drop(columns="_k").to_csv(os.path.join(TAB, "leakage_bias_main.csv"), index=False)
    cv_ = rd("leakage_simulation_coverage")
    pct = lambda v: f"{100 * v:.0f}"
    pd.DataFrame([{"_k": _sim_order(r_["factor"], r_["level"], r_["algorithm"]), **_sim_label(r_["factor"], r_["level"]),
                   "Algorithm": {"gbm": "Gradient boosting", "ridge": "Ridge"}[r_["algorithm"]],
                   "True r": f2s(r_["mean_truth"]), "Learner CI": pct(r_["coverage_learner_ci"]),
                   "Two-way CI": pct(r_["coverage_two_way_ci"]),
                   "Prediction interval": pct(r_["coverage_prediction_interval"]),
                   "True r (fold-sized models)": f2s(r_["mean_truth_fold_models"]),
                   "Two-way CI (fold-sized truth)": pct(r_["coverage_two_way_ci_fold"])}
                  for _, r_ in cv_.iterrows()]).sort_values("_k").drop(columns="_k").to_csv(
        os.path.join(TAB, "leakage_coverage_main.csv"), index=False)
    rm = rd("reference_viewer_model")
    rnd = lambda m_: "—" if not np.isfinite(m_) else (f"≤ {min(REF_SIZES)}" if m_ <= min(REF_SIZES) + 1e-9
                                                      else f"≈ {m_:.0f}")
    pd.DataFrame([{"Cohort": COH[r_["dataset"]], "Window": WLAB.get(r_["window"], r_["window"]),
                   "N viewers used for": r_["mechanism"],
                   "r reference-free": f2s(r_["r_reference_free"]), "r all viewers": f2s(r_["r_all_references"]),
                   "Break-even (viewers)": rnd(r_["m_break_even"]), "90 % of gain (viewers)": rnd(r_["m_90pct_gain"]),
                   "r archived references [CI]": cis(r_["r_archived_other_cohort_references"], r_["r_archived_lo2"],
                                                     r_["r_archived_hi2"])}
                  for _, r_ in rm[rm["window"].isin(["15s", "100%"])].sort_values(
                      ["dataset", "window"], key=lambda c: c.map({"EYE": 0, "MM": 1, "15s": 0, "100%": 1})).iterrows()]
                 ).to_csv(os.path.join(TAB, "reference_viewer_main.csv"), index=False)
    al = rd("reference_free_alternatives") if os.path.exists(os.path.join(TAB, "reference_free_alternatives.csv")) else None
    if al is not None and len(al):
        LBL = {"Reference-free eye + saliency synchrony": "saliency synchrony",
               "Reference-free eye + saliency synchrony [excl. Enzyme]": "saliency, no Enzyme",
               "Reference-free eye, self-referenced": "self-referenced",
               "Reference-free physiology + saliency synchrony": "saliency synchrony",
               "Reference-free physiology + saliency synchrony [excl. Enzyme]": "saliency, no Enzyme",
               "Reference-free physiology, self-referenced": "self-referenced"}
        al["_o"] = (al["dataset"].map({"EYE": 0, "MM": 1}) * 10 + al["model_a"].str.contains("self") * 4
                    + al["model_a"].str.contains("Enzyme") * 2 + al["window"].map({"15s": 0, "100%": 1}))
        pd.DataFrame([{"Cohort": COH[r_["dataset"]], "Alternative": LBL[r_["model_a"]],
                       "Window": WLAB.get(r_["window"], r_["window"]), "r reference-free": f2s(r_["r_b"]),
                       "r alternative": f2s(r_["r_a"]),
                       "Δr [95 % CI]": cis(r_["delta_r"], r_["lo95_2"], r_["hi95_2"]),
                       "q": p_apa(r_["q_fdr_two_way"]) if np.isfinite(r_["q_fdr_two_way"]) else "—",
                       "r with reference viewers": f2s(r_["r_reference_based"]) if np.isfinite(r_["r_reference_based"]) else "—"}
                      for _, r_ in al.sort_values("_o").iterrows()]).to_csv(
            os.path.join(TAB, "reference_free_alternatives_main.csv"), index=False)
    pd.DataFrame(ANALYSIS_REGISTER, columns=["id", "analysis", "status", "reported_in"]).to_csv(
        os.path.join(TAB, "analysis_register.csv"), index=False)


def post_tables():
    """Formatted tables and derived values, computed from the saved output tables.
    Returns a dict of values (written to results_values.json)."""
    t = pd.read_csv(os.path.join(TAB, "new_methods_comparison.csv"))
    ci = lambda r, a, b, c: f"{f2s(r[a])} [{f2s(r[b])}, {f2s(r[c])}]"
    supplement_tables()
    rows = []
    t3 = t[t["scheme"] == "T3"]
    keys = t3[["dataset", "features", "model", "mode"]].drop_duplicates()
    for _, k in keys.iterrows():
        on_ext = k["features"] in ("Eye + extended features", "All + extended features")
        if k["model"] not in ("ridge", "gbm") and on_ext and k["model"] != "stack":
            continue                       # learners on extended feature sets: supplement only
        g = t3[(t3["dataset"] == k["dataset"]) & (t3["features"] == k["features"]) & (t3["model"] == k["model"])
               & (t3["mode"] == k["mode"])].set_index("window")
        if "15s" not in g.index or "100%" not in g.index:
            continue
        a, b = g.loc["15s"], g.loc["100%"]
        feat = {"Eye": "pre-specified features", "All (Eye+EEG+HR)": "pre-specified features"}.get(k["features"], k["features"])
        rows.append({"Cohort": "Eye (Exp 1+3+4)" if k["dataset"] == "EYE" else "Multimodal (Exp 3+4)",
                     "Features": feat + (" (not re-centred)" if k["mode"] == "conv" else ""),
                     "Learner": MODEL_LABEL.get(k["model"], k["model"]),
                     "r 15 s [CI]": ci(a, "r", "r_lo2", "r_hi2"), "Δr 15 s [CI]": ci(a, "delta_r", "delta_lo2", "delta_hi2"),
                     "r 100 % [CI]": ci(b, "r", "r_lo2", "r_hi2"), "Δr 100 % [CI]": ci(b, "delta_r", "delta_lo2", "delta_hi2"),
                     "q 100 %": fr2(b["q_fdr"]), "_o": (k["dataset"], k["model"] != "ridge", k["features"])})
    nm = pd.DataFrame(rows).sort_values("_o").drop(columns="_o")
    nm.to_csv(os.path.join(TAB, "new_methods_main.csv"), index=False)
    fw = pd.read_csv(os.path.join(TAB, "feature_reliability_by_window.csv"))
    fr = pd.read_csv(os.path.join(TAB, "feature_reliability.csv"))
    sel = {"EYE": ["isc_gaze", "isc_pupil", "gaze_dist", "gaze_dens_1", "gaze_dens_3", "isc_gaze_lag", "fix_rate",
                   "blink_dur", "pupil_sd", "track_loss"],
           "MM": ["isc_eeg1", "isc_eeg2", "isc_eeg3", "rel_alpha_P", "rel_theta_F", "rel_beta_O", "hr_mean", "rmssd"]}
    out = []
    for dn, fs in sel.items():
        for f in fs:
            a = fw[(fw["dataset"] == dn) & (fw["feature"] == f)].set_index("window")
            b = fr[(fr["dataset"] == dn) & (fr["feature"] == f)]
            if not len(a):
                continue
            out.append({"Cohort": "Eye (Exp 1+3+4)" if dn == "EYE" else "Multimodal (Exp 3+4)", "Feature": f,
                        "Reliability 15 s": fr2(a.loc["15s", "spearman_brown"]),
                        "Reliability 100 %": fr2(a.loc["100%", "spearman_brown"]),
                        "Between-learner variance share": fr2(b["between_learner_variance_share"].iloc[0]) if len(b) else "NA",
                        "r with relative score (100 %)": fr2(b["r_with_relative_score_100"].iloc[0]) if len(b) else "NA"})
    pd.DataFrame(out).to_csv(os.path.join(TAB, "feature_reliability_main.csv"), index=False)
    import hashlib
    reg = os.path.join(OUT, "sealed_predictions_exp2_eye_model.csv")
    rec = os.path.join(OUT, "sealed_predictions_exp2_eye_model_recomputed.csv")
    same = (os.path.exists(rec) and hashlib.sha256(open(rec, "rb").read()).hexdigest()
            == hashlib.sha256(open(reg, "rb").read()).hexdigest())
    t3w = t3[t3["window"] == "100%"]
    v = {"n_rep_slow_t1": str(N_REP_SLOW["T1"]), "n_rep_slow_t3": str(N_REP_SLOW["T3"]),
         "sealed_reproduced": "reproduced" if same else "NOT reproduced",
         "n_newmethod_tests": str(len(t)), "n_newmethod_configs": str(len(t[["dataset", "features", "model", "mode", "scheme"]]
                                                                         .drop_duplicates())),
         "n_ext_configs_t3": str(len(t3w)),
         "n_ext_better_t3_100": str(int((t3w["delta_lo2"] > 0).sum())),
         "n_ext_worse_t3_100": str(int((t3w["delta_hi2"] < 0).sum())),
         "leak_n_learners": str(LEAK_N_LEARNERS), "leak_n_sim": str(N_LEAK_SIM),
         "n_perm_min_p": fr2(1 / (N_PERM + 1), 3),
         "decision_cost_ratio": str(DECISION_COST_RATIO),
         "decision_threshold": fr2(1 / (1 + DECISION_COST_RATIO), 2)}
    ls_ = pd.read_csv(os.path.join(TAB, "leakage_simulation_summary.csv"))
    cv_ = pd.read_csv(os.path.join(TAB, "leakage_simulation_coverage.csv"))
    gb = cv_                       # ranges over all conditions and both algorithms, as in Table S25
    v.update({"leak_max_bias": fr2(ls_[(ls_["algorithm"] == "gbm") & (ls_["scheme"] != LEAK_SCHEMES["joint"])]["mean_bias"].max()),
              "leak_joint_bias_min": fr2(ls_[ls_["scheme"] == LEAK_SCHEMES["joint"]]["mean_bias"].min()),
              "leak_joint_bias_max": fr2(ls_[ls_["scheme"] == LEAK_SCHEMES["joint"]]["mean_bias"].max()),
              "cov_learner_min": f"{100 * gb['coverage_learner_ci'].min():.0f}", "cov_learner_max": f"{100 * gb['coverage_learner_ci'].max():.0f}",
              "cov_two_way_min": f"{100 * gb['coverage_two_way_ci'].min():.0f}", "cov_two_way_max": f"{100 * gb['coverage_two_way_ci'].max():.0f}",
              "cov_pi_min": f"{100 * gb['coverage_prediction_interval'].min():.0f}",
              "cov_pi_max": f"{100 * gb['coverage_prediction_interval'].max():.0f}",
              "cov_two_way_fold_min": f"{100 * gb['coverage_two_way_ci_fold'].min():.0f}",
              "cov_two_way_fold_max": f"{100 * gb['coverage_two_way_ci_fold'].max():.0f}",
              "cov_learner_fold_min": f"{100 * gb['coverage_learner_ci_fold'].min():.0f}",
              "cov_learner_fold_max": f"{100 * gb['coverage_learner_ci_fold'].max():.0f}"})
    sv_ = pd.read_csv(os.path.join(TAB, "split_variability.csv")).set_index("scheme")
    v["split_max_range_t3"] = fr2(sv_.loc["T3", "max_range_over_repeats"])
    v["split_median_range_t3"] = fr2(sv_.loc["T3", "median_range_over_repeats"])
    ps_ = pd.read_csv(os.path.join(TAB, "pooling_sensitivity.csv"))
    v["pooling_max_drop"] = fr2((ps_["r_pooled"] - ps_["r_block_standardised"]).max())
    vm = pd.read_csv(os.path.join(TAB, "video_meta_analysis.csv"))
    g = vm[(vm["dataset"] == "EYE") & (vm["scheme"] == "T3") & (vm["window"] == "100%")].iloc[0]
    v["lovo_max_change_eye100"] = fr2(max(abs(g["lovo_min"] - g["r_pooled"]), abs(g["lovo_max"] - g["r_pooled"])))
    pp = pd.read_csv(os.path.join(TAB, "precision_planning.csv"))
    q = pp[(pp["dataset"] == "EYE") & (pp["window"] == "100%") & (pp["n_videos"] > 0)
           & (pp["ci95_halfwidth_r_at_observed"] <= 0.10)]
    if len(q):
        q = q.assign(cost=q["n_learners"] * q["n_videos"]).sort_values(["cost", "n_videos"]).iloc[0]
        v["plan_learners_for_010"], v["plan_videos_for_010"] = str(int(q["n_learners"])), str(int(q["n_videos"]))
    else:
        v["plan_learners_for_010"], v["plan_videos_for_010"] = "more than 800", "more than 80"
    cf = pd.read_csv(os.path.join(TAB, "corrca_filter_leakage.csv"))
    cf = cf[cf["scheme"] == "T3"]
    v["corrca_n_t3"] = str(len(cf))
    v["corrca_max_abs_delta_t3"] = fr2(cf["delta_r"].abs().max())
    rr_ = pd.read_csv(os.path.join(TAB, "results_repeated_cv.csv"))
    sel_ = lambda dn, f: rr_[(rr_["dataset"] == dn) & (rr_["features"] == f) & (rr_["scheme"] == "T3") & (rr_["model"] == "ridge")
                             & (rr_["mode"] == "dg") & rr_["window"].isin(["15s", "100%"])].set_index("window")["r"]
    v["trackloss_max_change"] = fr2(max((sel_("EYE", "Eye [excl. track loss > 50%]") - sel_("EYE", "Eye")).abs().max(),
                                        (sel_("MM", "All (Eye+EEG+HR) [excl. track loss > 50%]")
                                         - sel_("MM", "All (Eye+EEG+HR)")).abs().max()))
    gb_ = rr_[(rr_["dataset"] == "MM") & (rr_["features"] == "All (Eye+EEG+HR)") & (rr_["scheme"] == "T3")
              & (rr_["model"] == "gbm") & (rr_["mode"] == "dg")].set_index("window")["r"]
    rg_ = rr_[(rr_["dataset"] == "MM") & (rr_["features"] == "All (Eye+EEG+HR)") & (rr_["scheme"] == "T3")
              & (rr_["model"] == "ridge") & (rr_["mode"] == "dg")].set_index("window")["r"]
    dl_ = (gb_ - rg_).reindex(["25%", "50%", "75%", "100%"])
    v["gbm_mm_later_dmin"], v["gbm_mm_later_dmax"] = fr2(dl_.min()), fr2(dl_.max())
    for k_, f_ in (("retro_phys", "Retrospective profile: other-video physiology"),
                   ("retro_scores", "Retrospective profile: other-video scores")):
        q_ = rr_[(rr_["dataset"] == "EYE") & (rr_["features"] == f_) & (rr_["scheme"] == "T3")
                 & (rr_["model"] == "ridge") & (rr_["mode"] == "dg")].set_index("window")["r"]
        v[f"{k_}_15"], v[f"{k_}_100"] = fr2(q_["15s"]), fr2(q_["100%"])
    cn_ = pd.read_csv(os.path.join(TAB, "results_cnn.csv"))
    cn_ = cn_[cn_["scheme"] == "T3"].set_index(["dataset", "window"])["r"]
    for dn_ in ("EYE", "MM"):
        for w_ in ("15s", "100%"):
            v[f"cnn_{dn_.lower()}_{'15' if w_ == '15s' else '100'}"] = fr2(cn_.loc[(dn_, w_)])
    sp_ = os.path.join(TAB, "saliency_alignment.csv")                   # exploratory saliency analysis (A22)
    if os.path.exists(sp_):
        sa_ = pd.read_csv(sp_)
        lg_ = lambda x: f"{x:.2f}".replace("-", "−")
        v["sal_lag_min"], v["sal_lag_max"] = lg_(sa_["best_lag_s"].min()), lg_(sa_["best_lag_s"].max())
        v["sal_lag_median"] = lg_(sa_["best_lag_s"].median())
        v["sal_r0_min"], v["sal_r0_max"] = fr2(sa_["r_lag0"].min()), fr2(sa_["r_lag0"].max())
        v["sal_lag_list"] = "; ".join(f"{VIDEO_TITLE[r_['video']]}, {lg_(r_['best_lag_s'])} s "
                                      f"(search ±{r_['lag_search_s']:.0f} s; *r* = {fr2(r_['r_lag0'])} at zero lag "
                                      f"and {fr2(r_['r_best'])} at the best lag)"
                                      for _, r_ in sa_.iterrows())
        v["sal_n_lag_gt2"] = str(int((sa_["best_lag_s"].abs() > 2).sum()))
        # offsets beyond ±2 s whose peak is weak (r < .30 at the best lag): the offset itself is uncertain
        wk_ = sa_[(sa_["best_lag_s"].abs() > 2) & (sa_["r_best"] < 0.30)]
        v["sal_weak_peak"] = "; ".join(f"{VIDEO_TITLE[r_['video']]} ({lg_(r_['best_lag_s'])} s, *r* = "
                                       f"{fr2(r_['r_best'])} at the best lag vs {fr2(r_['r_lag0'])} at zero lag)"
                                       for _, r_ in wk_.iterrows())
        v["sal_n_weak_peak"] = str(len(wk_))
        v["sal_access_date"] = "December 2, 2026"
        alr_ = pd.read_csv(os.path.join(TAB, "reference_free_alternatives.csv"))
        sal_ = alr_[alr_["model_a"].str.contains("saliency")]
        v["sal_max_abs_delta"] = fr2(sal_.loc[~sal_["sensitivity"], "delta_r"].abs().max())
        v["sal_max_abs_delta_excl"] = fr2(sal_.loc[sal_["sensitivity"], "delta_r"].abs().max())
        v["sal_n_longer"] = str(int((sa_["youtube_s"] >= sa_["recording_s"]).sum()))
        en_ = sa_[sa_["youtube_s"] < sa_["recording_s"]]
        v["sal_short_videos"] = ", ".join(en_["video"]) if len(en_) else "none"
        v["sal_short_cover"] = ", ".join(f"{c:.0f} of {r_:.0f} s" for c, r_ in zip(en_["covered_s"], en_["recording_s"]))
        import saliency_reference as SR_
        mmss = lambda x: f"{int(x) // 60}:{int(round(x)) % 60:02d}"
        v["sal_video_list"] = "; ".join(
            f"{VIDEO_TITLE[r_['video']]}, https://www.youtube.com/watch?v={SR_.YOUTUBE[r_['video']]}, "
            f"0:00–{mmss(min(r_['recording_s'], r_['youtube_s']))}" for _, r_ in sa_.iterrows())
    jp = os.path.join(OUT, "sealed_exp2_evaluation.json")             # sealed Exp 2 test (BBBD version 1.2 labels)
    if os.path.exists(jp):
        ev = json.load(open(jp))
        dev = ev.get("development_estimate_T3_100", {})
        v.update({"sealed_gate_acc": fr2(ev["label_gate"]["mean_proportion_correct"]),
                  "sealed_gate_sb": fr2(ev["label_gate"]["split_half_spearman_brown"]),
                  "sealed_hash": "matched" if ev["sha256_matches_registered"] else "did not match",
                  "sealed_overlap": "overlapped" if ev.get("consistent_with_development") else "did not overlap",
                  "sealed_n_eval": str(ev["results"]["100%"]["n_learners"]),
                  "sealed_n_eval_rec": str(ev["results"]["100%"]["n_recordings"]),
                  "sealed_dev_ci": f"{fr2(dev.get('r'))} [{fr2(dev.get('two_way_lo'))}, {fr2(dev.get('two_way_hi'))}]"})
    return v


# %% Key results and reported values
def write_key_results(desc, rel, ver, sca, val, res, prim, ni, mx, fr, conf, c3, cal, cnn_res, secs,
                      comps, ab, bk, tw, splitvar, S):
    L = ["# Key results (auto-generated by early_prediction_analysis.py)\n",
         f"Config: {json.dumps(S['config'])}\n", "## Datasets\n" + md_table(desc),
         "\n## Observed seconds per window\n" + md_table(secs),
         "\n## Outcome audit\n" + md_table(rel), "\n## Exp 2 verification\n" + md_table(ver, 4),
         "\n## Scoring consistency (Exp 1, Exp 2)\n" + md_table(sca, 3),
         "\n## Construct validity\n" + md_table(val, 4),
         "\n## Primary family (development, T3, permutation of reported statistic, Holm)\n" + md_table(prim, 4)]
    cols = ["dataset", "features", "scheme", "model", "mode", "window", "n", "n_learners", "n_cells", "r", "r_lo",
            "r_hi", "r_sd_repeats", "AUC", "r_pooled_v2metric", "r_within_learner", "r_between_learner"]
    L += ["\n## Repeated-CV results (within-video r; development learners)\n" + md_table(res[cols]),
          "\n## Split-to-split variability\n" + md_table(splitvar),
          "\n## Paired comparisons\n" + md_table(comps),
          "\n## Non-inferiority (early vs full)\n" + md_table(ni),
          "\n## Two-way (learner x video) bootstrap\n" + md_table(tw),
          "\n## Absolute-score estimand (R2)\n" + md_table(ab),
          "\n## Mixed models\n" + md_table(mx),
          "\n## Feature reliability\n" + md_table(fr),
          "\n## Validation subset and Exp 5\n" + md_table(
              conf[["dataset", "scheme", "reference", "window", "n", "n_learners", "r", "r_lo", "r_hi", "p_perm", "AUC",
                    "r_within_learner", "r_between_learner"]]),
          "\n## Within-learner gaze ISC, original validation subset\n" + md_table(c3),
          "\n## Calibration\n" + md_table(cal),
          "\n## Subgroups\n" + md_table(bk),
          "\n## Temporal CNN\n" + md_table(cnn_res[["dataset", "scheme", "window", "r", "r_lo", "r_hi", "AUC"]]),
          f"\n## Sealed Exp 2 predictions\n{json.dumps(S.get('sealed_exp2'))}\n"]
    with open(os.path.join(OUT, "key_results.md"), "w", encoding="utf8") as fh:
        fh.write("\n".join(L))


def build_values(D, desc, rel, ver, sca, val, res, prim, ni, mx, fr, conf, c3, cal, cnn_res, secs, comps,
                 ab, bk, tw, splitvar, seal, S, gamma):
    """Scalars not directly addressable in a table (table values are resolved directly)."""
    v = {"corrca_gamma": f"{gamma:g}", "n_perm": f"{N_PERM:,}", "n_boot": f"{N_BOOT:,}", "n_boot2": f"{N_BOOT2:,}",
         "n_rep_t1": str(N_REP_T1), "n_rep_t3": str(N_REP_T3), "seed": str(SEED),
         "sealed_sha256": seal["sha256"], "sealed_n_learners": str(seal["n_learners"]),
         "sealed_n_recordings": str(seal["n_recordings"]),
         "track_loss_dev_gt50": str(S["track_loss_100"]["n_gt_0p5_dev"]),
         "secs_median_25": f"{secs['25%'].median():.0f}", "secs_median_50": f"{secs['50%'].median():.0f}",
         "secs_median_75": f"{secs['75%'].median():.0f}", "secs_median_100": f"{secs['100%'].median():.0f}",
         "dur_min": f"{secs['dur_s'].min():.0f}", "dur_max": f"{secs['dur_s'].max():.0f}",
         "n_videos_total": str(secs["video"].nunique())}
    for k, val_ in S["versions"].items():
        v[f"ver_{k}"] = str(val_)
    mxe = mx[~mx["predictor"].str.startswith("OOF") & mx["q_within"].notna()]
    v["min_q_within"] = fr2(mxe["q_within"].min())
    v["max_abs_b_within"] = fr2(mxe["b_within"].abs().max())
    return v


if __name__ == "__main__":
    main()
