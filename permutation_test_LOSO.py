"""
Permutation test for the aggregated LOSO subject-level Macro-F1
(SVM after feature selection).

Question tested: is the observed subject-level Macro-F1 higher than expected
if the PsA / control labels carried no information? Labels are permuted at
SUBJECT level (the class balance 13 vs 12 is preserved), the whole LOSO is
rerun, and the Macro-F1 of each permutation is compared with the observed one.

Configuration taken from the real LOSO run (SVM, bestk_sweep):
  - features : Morlet similarity of EGG2 and EGG3 (CH2_morlet_sim, CH3_morlet_sim),
               selected in 25/25 folds (CH4_morlet_sim in 1/25 folds only)
  - SVM      : C=0.1, kernel='rbf', gamma='auto' (the value chosen in 22/25 folds;
               the other folds chose C=10 and/or kernel='linear')
  - decision : strict majority (> 50 % of segments pathological; ties -> control)

Two modes
---------
--mode fixed     Features are FIXED to the two Morlet features for every permutation.
                 Cheap, but optimistic (anti-conservative): those two features were
                 picked out of ~70 candidates BECAUSE they separate the real labels,
                 and the permuted runs do not pay that "selection price".
--mode reselect  Inside every LOSO fold of every permutation the features are
                 selected again from the permuted labels: prepare_features
                 (variance + correlation filter, label-independent, computed once per
                 fold) followed by SelectKBest(f_classif, k=2). This is the fairer
                 null and is the one to report. Hyper-parameters stay fixed (the
                 grid search is not repeated for each permutation).

Usage (from the project root):
    python permutation_test_LOSO.py --mode reselect
    python permutation_test_LOSO.py --mode fixed --n-perm 1000
"""

import argparse
import warnings

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ------------------------------------------------------------------------------------------------------------------- #
# configuration
# ------------------------------------------------------------------------------------------------------------------- #
DATA_PATH = "saved_models_out_NaN/df_features.joblib"
OUT_PATH = "loso_permutation_test_svm.joblib"
N_PERMUTATIONS = 1000
SEED = 42

FIXED_FEATURES = ["CH2_morlet_sim", "CH3_morlet_sim"]
SVM_PARAMS = {"C": 0.1, "kernel": "rbf", "gamma": "auto"}
# Parameters of the SVM that are NOT in the grid (see _build_model / MODELS_DICT), e.g.
# {"class_weight": "balanced", "random_state": 0}. They must match the real run.
SVM_EXTRA_PARAMS = {}
K_SELECT = 2

# same values as loso_evaluation.py
VARIANCE_THRESHOLD = 0.0
CORRELATION_THRESHOLD = 0.85
EXCLUDE = {"label", "subject_id", "_is_clean", "start_index", "duration_sec", "n_segments_total"}


# ------------------------------------------------------------------------------------------------------------------- #
# helpers
# ------------------------------------------------------------------------------------------------------------------- #

def _make_model(mode: str) -> Pipeline:
    steps = [("scaler", StandardScaler())]
    if mode == "reselect":
        steps.append(("selector", SelectKBest(f_classif, k=K_SELECT)))
    steps.append(("clf", SVC(**SVM_PARAMS, **SVM_EXTRA_PARAMS)))
    return Pipeline(steps)


def _build_folds(df: pd.DataFrame, subjects: list, mode: str) -> list:
    """Label-independent part of every LOSO fold, computed once."""
    feat_cols = [c for c in df.columns if c not in EXCLUDE]
    if mode == "reselect":
        from ml.feature_selection import prepare_features  # project module

    folds = []
    for s in subjects:
        test_mask = (df["subject_id"] == s).values
        train_mask = ~test_mask
        if mode == "fixed":
            X_tr = df.loc[train_mask, FIXED_FEATURES].values
            X_te = df.loc[test_mask, FIXED_FEATURES].values
        else:
            X_tr_df, X_te_df = prepare_features(
                df.loc[train_mask, feat_cols], df.loc[test_mask, feat_cols],
                variance_threshold=VARIANCE_THRESHOLD,
                correlation_threshold=CORRELATION_THRESHOLD,
            )
            X_tr, X_te = X_tr_df.values, X_te_df.values
        folds.append((train_mask, test_mask, X_tr, X_te))
    return folds


def _loso(folds: list, y_seg: np.ndarray, mode: str):
    """One full LOSO with the given segment labels -> (subject-level Macro-F1, n correct)."""
    y_true, y_pred = [], []
    for train_mask, test_mask, X_tr, X_te in folds:
        model = _make_model(mode)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_tr, y_seg[train_mask])
        seg_pred = model.predict(X_te)
        # strict majority: pathological only if MORE than 50 % of the segments are
        y_pred.append(int(2 * int((seg_pred == 1).sum()) > len(seg_pred)))
        y_true.append(int(y_seg[test_mask][0]))
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return f1, int(np.sum(np.array(y_true) == np.array(y_pred)))


def _one_permutation(seed_seq, folds, codes, subject_labels, mode) -> float:
    rng = np.random.default_rng(seed_seq)
    permuted = rng.permutation(subject_labels)      # shuffle labels across SUBJECTS
    return _loso(folds, permuted[codes], mode)[0]


# ------------------------------------------------------------------------------------------------------------------- #
# main
# ------------------------------------------------------------------------------------------------------------------- #

def run(mode: str, n_perm: int, n_jobs: int, data_path: str, out_path: str) -> None:
    df = joblib.load(data_path)
    subjects = sorted(df["subject_id"].unique())
    codes = pd.Categorical(df["subject_id"], categories=subjects).codes     # row -> subject index
    subject_labels = (df.groupby("subject_id")["label"]
                      .agg(lambda s: int(s.mode()[0])).loc[subjects].values)

    folds = _build_folds(df, subjects, mode)

    observed_f1, observed_correct = _loso(folds, subject_labels[codes], mode)
    print(f"Mode: {mode}  |  subjects: {len(subjects)}  |  permutations: {n_perm}")
    print(f"Observed (fixed configuration): Macro-F1 = {observed_f1:.4f}, correct = {observed_correct}/{len(subjects)}")
    print("  -> compare with the real LOSO (20/25, Macro-F1 0.799); small differences are expected because "
          "3 folds used C=10 and/or a linear kernel, and 1 fold used 3 features.")

    seeds = np.random.SeedSequence(SEED).spawn(n_perm)
    permuted_f1s = np.array(Parallel(n_jobs=n_jobs)(
        delayed(_one_permutation)(ss, folds, codes, subject_labels, mode) for ss in seeds
    ))

    # +1 correction: the observed labelling is itself one of the possible permutations
    p_value = (1 + np.sum(permuted_f1s >= observed_f1 - 1e-12)) / (1 + n_perm)

    print(f"\nPermuted Macro-F1: mean = {permuted_f1s.mean():.4f}, "
          f"95th percentile = {np.percentile(permuted_f1s, 95):.4f}, max = {permuted_f1s.max():.4f}")
    print(f"Empirical p-value (>= observed, +1 corrected): {p_value:.4f}")

    joblib.dump({"mode": mode, "observed_f1": observed_f1, "observed_correct": observed_correct,
                 "permuted_f1s": permuted_f1s, "p_value": p_value, "n_permutations": n_perm},
                out_path)
    print(f"[save] {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["fixed", "reselect"], default="fixed")
    ap.add_argument("--n-perm", type=int, default=N_PERMUTATIONS)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--data", default=DATA_PATH)
    ap.add_argument("--out", default=OUT_PATH)
    args = ap.parse_args()
    run(args.mode, args.n_perm, args.n_jobs, args.data, args.out)
