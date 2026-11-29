"""
a_baseline.py - Part A: untuned baseline models, stratified CV, generalization gap
(Train vs. Validation BCE), error analysis, and per-family shortlist.

Baseline cross-validation uses the TRAINING split only; validation and test splits
are never used here. Pure library defaults (seeds + execution flags only), no tuning,
no feature selection, and zero imports from Part B.

Usage:
    python a_baseline.py                 # full multi-seed 5-fold baseline + diagnostics
    python a_baseline.py --single-seed   # fast 1-seed check (seed 42 only)
"""
from __future__ import annotations

import itertools
import os
import sys
import threading
import time
import warnings
from contextlib import contextmanager, nullcontext
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from load import CFG, RANDOM_SEED, load_dataset, make_seeds, train_val_test

# --------------------------------------------------------------------------- #
# Config-driven settings
# --------------------------------------------------------------------------- #
BASELINE_DIR = Path(CFG["paths"]["baseline_dir"])
CV_FOLDS = int(CFG["cv"]["baseline_folds"])
SEEDS = make_seeds()
CPU_JOBS = max(1, (os.cpu_count() or 2) - 2)

# Probe size for measuring training-fold BCE (keeps k-NN scoring fast)
_baseline_cfg = CFG.get("baseline", {})
TRAIN_PROBE_ROWS = int(
    _baseline_cfg.get("train_probe_rows", _baseline_cfg.get("curve_probe_rows", 8000))
)

# Robustness slices under different URL / lookup conditions.
SLICES = {
    "URL has no query params": lambda X: X["params_length"] == -1,
    "URL has query params": lambda X: X["params_length"] != -1,
    "short URL (below median length)": lambda X: X["length_url"] < X["length_url"].median(),
    "long URL (median length or more)": lambda X: X["length_url"] >= X["length_url"].median(),
    "domain activation time unavailable (-1)": lambda X: X["time_domain_activation"] == -1,
}

# Shortlist families (fixed before looking at results).
FAMILIES = {
    "Linear / probabilistic": ["Logistic Regression", "LDA"],
    "Distance / geometric": ["k-NN", "SVM"],
    "Tree-based": ["Random Forest", "LightGBM"],
    "Neural network": ["MLP", "TabNet"],
}
FAMILY_COLORS = {
    "Linear / probabilistic": "#4c78a8",
    "Distance / geometric": "#f58518",
    "Tree-based": "#54a24b",
    "Neural network": "#b279a2",
}
# 3 = easiest to interpret (justified in the report).
INTERPRETABILITY = {
    "Logistic Regression": 3, "LDA": 3, "Random Forest": 2,
    "LightGBM": 2, "k-NN": 2, "SVM": 1, "MLP": 1, "TabNet": 1,
}

ALL_MODEL_NAMES = [
    "Logistic Regression", "LDA",       # Linear / probabilistic
    "k-NN", "SVM",                      # Distance / geometric
    "Random Forest", "LightGBM",        # Tree-based (bagging & boosting)
    "MLP", "TabNet",                    # Neural network
]

METRIC_COLS = [
    "Accuracy", "Precision", "Recall", "F1", "FPR",
    "ROC_AUC", "MCC", "PR_AUC", "LogLoss",
]

warnings.filterwarnings("ignore", category=ConvergenceWarning)

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    from pytorch_tabnet.tab_model import TabNetClassifier
    HAS_TABNET = True
except ImportError:
    HAS_TABNET = False


# --------------------------------------------------------------------------- #
# Progress helpers (visual feedback only -- zero impact on model behavior)
# --------------------------------------------------------------------------- #
@contextmanager
def live_spinner(label: str):
    """Display an animated spinner with a live elapsed-time counter during blocking calls."""
    stop_event = threading.Event()
    start = time.time()

    def _spin():
        for frame in itertools.cycle(["|", "/", "-", "\\"]):
            if stop_event.is_set():
                break
            elapsed = time.time() - start
            sys.stdout.write(f"\r  {frame} {label} ... {elapsed:6.1f}s elapsed")
            sys.stdout.flush()
            time.sleep(0.2)

    thread = threading.Thread(target=_spin, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop_event.set()
        thread.join()
        sys.stdout.write("\r" + " " * 70 + "\r")
        sys.stdout.flush()


def lgbm_tqdm_callback(total_trees: int):
    """Return a LightGBM callback that updates a tqdm bar per boosting iteration."""
    if not HAS_TQDM:
        return None
    pbar = tqdm(total=total_trees, desc="  LightGBM trees", unit="tree", leave=False)

    def _callback(env):
        pbar.update(1)
        if env.iteration + 1 >= env.end_iteration:
            pbar.close()

    _callback.order = 10
    return _callback


# --------------------------------------------------------------------------- #
# Model registry -- pure library defaults (seeds + execution flags only)
# --------------------------------------------------------------------------- #
def build_models() -> dict:
    """Build baseline models with pure library defaults.

    Minimal required preprocessing: scale-sensitive models (LR, LDA, k-NN, SVM, MLP)
    wrap StandardScaler inside a Pipeline so scaling is re-fitted inside each training
    fold with zero leakage. Trees are scale-invariant and left unscaled. TabNet is
    scaled inside fit_predict because it is not sklearn-clonable.
    """
    def scaled(estimator):
        return make_pipeline(StandardScaler(), estimator)

    models = {
        "Logistic Regression": scaled(LogisticRegression(random_state=RANDOM_SEED)),
        "LDA": scaled(LinearDiscriminantAnalysis()),
        "k-NN": scaled(KNeighborsClassifier(n_jobs=max(2, CPU_JOBS))),
        "SVM": scaled(SVC(random_state=RANDOM_SEED, probability=True)),
        "Random Forest": RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=max(2, CPU_JOBS)),
        "MLP": scaled(MLPClassifier(random_state=RANDOM_SEED)),
    }
    if HAS_LGBM:
        models["LightGBM"] = LGBMClassifier(
            random_state=RANDOM_SEED, verbosity=-1, n_jobs=max(2, CPU_JOBS)
        )
    else:
        print("[skip] LightGBM not installed (`pip install lightgbm`) -- skipping.")
    if HAS_TABNET:
        models["TabNet"] = None  # built fresh inside fit_predict (not sklearn-clonable)
    else:
        print("[skip] pytorch-tabnet not installed (`pip install pytorch-tabnet torch`) -- skipping.")
    return models


def fit_predict(name: str, model, X_train, y_train, X_eval, seed: int = RANDOM_SEED):
    """Fit one model on (X_train, y_train) and predict X_eval.

    Returns (y_pred, y_score, is_proba, fit_seconds).
    """
    if name == "TabNet":
        scaler = StandardScaler().fit(X_train)
        X_fit_array = scaler.transform(X_train).astype(np.float32)
        X_eval_array = scaler.transform(X_eval).astype(np.float32)
        clf = TabNetClassifier(seed=seed, verbose=0)
        start = time.time()
        clf.fit(X_fit_array, y_train.to_numpy(dtype=np.int64))
        fit_sec = time.time() - start
        return clf.predict(X_eval_array), clf.predict_proba(X_eval_array)[:, 1], True, fit_sec

    clf = model
    start = time.time()
    if name == "LightGBM" and HAS_TQDM:
        clf.fit(X_train, y_train, callbacks=[lgbm_tqdm_callback(clf.n_estimators)])
    else:
        clf.fit(X_train, y_train)
    fit_sec = time.time() - start

    y_pred = clf.predict(X_eval)
    if hasattr(clf, "predict_proba"):
        probabilities = clf.predict_proba(X_eval)
        y_score = probabilities[:, list(clf.classes_).index(1)]
        is_proba = True
    elif hasattr(clf, "decision_function"):
        y_score = clf.decision_function(X_eval)
        is_proba = False
    else:
        y_score = None
        is_proba = False
    return y_pred, y_score, is_proba, fit_sec


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _safe_bce(y_true, y_score, is_proba: bool) -> float:
    if not is_proba or y_score is None:
        return float("nan")
    return float(log_loss(y_true, np.clip(np.asarray(y_score, dtype=float), 1e-7, 1.0 - 1e-7)))


def compute_metrics(y_true, y_pred, y_score, is_proba: bool = False) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else float("nan")
    try:
        roc_auc = roc_auc_score(y_true, y_score) if y_score is not None else float("nan")
    except ValueError:
        roc_auc = float("nan")
    pr_auc = average_precision_score(y_true, y_score) if y_score is not None else float("nan")

    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "Recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "F1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "FPR": fpr,
        "ROC_AUC": roc_auc,
        "MCC": matthews_corrcoef(y_true, y_pred),
        "PR_AUC": pr_auc,
        "LogLoss": _safe_bce(y_true, y_score, is_proba),
    }


# --------------------------------------------------------------------------- #
# Cross-validation (100% fold fits + training-probe BCE for generalization gap)
# --------------------------------------------------------------------------- #
def cross_validate_model(
    name: str,
    model,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = CV_FOLDS,
    seed: int = RANDOM_SEED,
):
    """Stratified k-fold CV for one model, recording both validation metrics and train BCE."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_pred = pd.Series(np.nan, index=X.index, dtype=float)
    oof_score = pd.Series(np.nan, index=X.index, dtype=float)
    rows = []

    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y), start=1):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
        n_te = len(X_te)

        # Score a probe of the training fold in the same pass to measure Train BCE
        probe = X_tr.iloc[: min(len(X_tr), TRAIN_PROBE_ROWS)]
        y_probe = y_tr.iloc[: len(probe)]
        X_eval = pd.concat([X_te, probe])

        fold_model = clone(model) if model is not None else None
        if fold_model is not None:
            fold_model.set_params(
                **{k: seed for k in fold_model.get_params() if k.endswith("random_state")}
            )

        spinner = (
            nullcontext()
            if (name == "LightGBM" and HAS_TQDM)
            else live_spinner(f"{name} seed {seed} fold {fold}/{n_splits}")
        )
        with spinner:
            y_pred, y_score, is_proba, fit_sec = fit_predict(
                name, fold_model, X_tr, y_tr, X_eval, seed=seed
            )

        y_pred = np.asarray(y_pred)
        y_score = None if y_score is None else np.asarray(y_score)
        va_pred = y_pred[:n_te]
        va_score = None if y_score is None else y_score[:n_te]
        tr_score = None if y_score is None else y_score[n_te:]

        metrics = compute_metrics(y_te, va_pred, va_score, is_proba=is_proba)
        metrics["Train_LogLoss"] = _safe_bce(y_probe, tr_score, is_proba)
        metrics.update({"Seed": seed, "Fold": fold, "Time_Sec": round(fit_sec, 2)})
        rows.append(metrics)

        oof_pred.iloc[test_idx] = va_pred
        if va_score is not None:
            oof_score.iloc[test_idx] = va_score

        ll_str = "N/A" if np.isnan(metrics["LogLoss"]) else f"{metrics['LogLoss']:.4f}"
        print(
            f"  seed {seed} fold {fold}/{n_splits} | fit {fit_sec:6.1f}s | "
            f"PR-AUC={metrics['PR_AUC']:.4f} F1={metrics['F1']:.4f} BCE={ll_str}"
        )

    return pd.DataFrame(rows), oof_pred.astype(int), oof_score


def summarise_cv(fold_results: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collapse per-fold metrics into mean/std tables (numeric + report-friendly)."""
    numeric_rows = []
    for name, fold_df in fold_results.items():
        row = {
            "Model": name,
            "Mean_Fold_Time_Sec": fold_df["Time_Sec"].mean(),
            "Train_LogLoss_mean": fold_df["Train_LogLoss"].mean(),
            "Train_LogLoss_std": fold_df["Train_LogLoss"].std(ddof=1),
        }
        for col in METRIC_COLS:
            row[f"{col}_mean"] = fold_df[col].mean()
            row[f"{col}_std"] = fold_df[col].std(ddof=1)
        row["BCE_Gap"] = row["LogLoss_mean"] - row["Train_LogLoss_mean"]
        numeric_rows.append(row)

    numeric = (
        pd.DataFrame(numeric_rows)
        .sort_values("PR_AUC_mean", ascending=False)
        .reset_index(drop=True)
    )

    pretty = numeric[["Model"]].copy()
    for col in METRIC_COLS:
        pretty[col] = [
            "N/A" if pd.isna(m) else f"{m:.4f} ± {s:.4f}"
            for m, s in zip(numeric[f"{col}_mean"], numeric[f"{col}_std"])
        ]
    pretty["Mean_Fold_Time_Sec"] = numeric["Mean_Fold_Time_Sec"].round(2)
    return numeric, pretty


# --------------------------------------------------------------------------- #
# Generalization gap plot (Train BCE vs. Validation BCE — Distance to Ideal)
# --------------------------------------------------------------------------- #
def plot_generalization_gap(numeric: pd.DataFrame, out_dir: Path) -> None:
    """Plot Validation BCE vs. Training BCE with (0, 0) as the Ideal Target.

    - Closer to (0, 0)      = stronger overall calibration & accuracy
    - Below the y = x line  = overfitting (validation loss > training loss)
    - Upper-right near y=x  = underfitting / high bias (both losses high)
    """
    valid = numeric.dropna(subset=["LogLoss_mean", "Train_LogLoss_mean"]).copy()
    omitted = numeric[numeric["LogLoss_mean"].isna()]["Model"].tolist()
    if valid.empty:
        return

    family_of = {m: f for f, members in FAMILIES.items() for m in members}
    fig, ax = plt.subplots(figsize=(7.4, 5.8))

    max_val = float(
        max(
            (valid["LogLoss_mean"] + valid["LogLoss_std"].fillna(0)).max(),
            (valid["Train_LogLoss_mean"] + valid["Train_LogLoss_std"].fillna(0)).max(),
        )
    )
    lim = max(0.35, max_val * 1.15)
    pad = lim * 0.04

    # Zero-overfitting diagonal (Train BCE = Val BCE) + subtle zone shading
    ax.plot([0, lim], [0, lim], ls="--", color="#888888", lw=1.2, label="Zero gap (Train = Val)", zorder=1)
    ax.fill_between([0, lim], [0, 0], [0, lim], color="#e45756", alpha=0.05, zorder=0)
    ax.text(
        lim * 0.96, lim * 0.12, "Overfitting zone\n(Val BCE > Train BCE)",
        ha="right", va="bottom", fontsize=8, color="#b03a39", alpha=0.85,
    )
    ax.text(
        lim * 0.68, lim * 0.78, "Underfitting / high bias\n(both losses high)",
        ha="center", va="bottom", fontsize=8, color="#555555", alpha=0.85,
    )

    # Ideal target pentagon at (0, 0)
    ax.scatter(
        [0.0], [0.0], marker="p", s=190, color="#6d7f91", edgecolor="white",
        linewidth=1.0, zorder=5, label="Ideal target (0, 0)",
    )

    # Plot each probabilistic baseline model colored by family
    seen_families = set()
    for _, row in valid.iterrows():
        name = row["Model"]
        fam = family_of.get(name, "Other")
        color = FAMILY_COLORS.get(fam, "#333333")
        x, y = float(row["LogLoss_mean"]), float(row["Train_LogLoss_mean"])
        xerr = float(row["LogLoss_std"]) if pd.notna(row["LogLoss_std"]) else 0.0
        yerr = float(row["Train_LogLoss_std"]) if pd.notna(row["Train_LogLoss_std"]) else 0.0

        lbl = fam if fam not in seen_families else None
        seen_families.add(fam)

        ax.errorbar(
            x, y, xerr=xerr, yerr=yerr, fmt="o", color=color, ecolor=color,
            elinewidth=1.1, capsize=3, markersize=8, markeredgecolor="white",
            markeredgewidth=0.9, label=lbl, zorder=4,
        )
        offsets = {
            "LightGBM": (-10, 10),
            "MLP": (8, -14),
            "Random Forest": (8, -4),
            "TabNet": (8, 6),
        }
        dx, dy = offsets.get(name, (6, 5))
        ha = "right" if dx < 0 else "left"
        ax.annotate(
            f"{name}\n(gap={x - y:+.3f})",
            xy=(x, y), xytext=(dx, dy), textcoords="offset points",
            ha=ha, fontsize=7.8, color="#222222", zorder=6,
        )

    if omitted:
        note = "Excluded (no probabilities):\n" + ", ".join(f"{m} (default probability=False)" for m in omitted)
        ax.text(
            0.02, 0.98, note, transform=ax.transAxes, ha="left", va="top",
            fontsize=7.5, color="#444444",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.9),
        )

    ax.set_xlim(-pad, lim)
    ax.set_ylim(-pad, lim)
    ax.set_xlabel("Validation Binary Cross-Entropy (Log-Loss)  [← closer to ideal]", fontsize=9.5)
    ax.set_ylabel("Training Binary Cross-Entropy (Log-Loss)  [↓ closer to ideal]", fontsize=9.5)
    ax.set_title("Part A — Baseline Generalization Gap (Distance to Ideal Target, 111 Features)", fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper left" if not omitted else "center left", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_dir / "generalization_gap_bce.png", dpi=150)
    plt.close(fig)


def first_fold(X: pd.DataFrame, y: pd.Series, n_splits: int = CV_FOLDS):
    """Fold-1 split of the same CV used in the baseline: (X_fit, y_fit, X_held, y_held)."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    tr, te = next(iter(cv.split(X, y)))
    return X.iloc[tr], y.iloc[tr], X.iloc[te], y.iloc[te]


# --------------------------------------------------------------------------- #
# Main baseline runner
# --------------------------------------------------------------------------- #
def run_baseline(single_seed: bool = False) -> None:
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test(df)

    non_numeric = X_train.select_dtypes(exclude="number").columns.tolist()
    if non_numeric:
        raise TypeError(
            "Baseline models require numeric features. "
            f"Non-numeric columns found: {non_numeric[:20]}. "
            "Handle encoding in the separately documented preprocessing stage."
        )

    seeds_to_run = SEEDS[:1] if single_seed else SEEDS
    print(
        f"Train: {len(X_train):,} | Validation: {len(X_val):,} "
        f"| Held-out test: {len(X_test):,} | Features: {X_train.shape[1]}"
    )
    print(
        f"{CV_FOLDS}-fold stratified CV x {len(seeds_to_run)} seed(s) {seeds_to_run} "
        "on the training split only (validation and test splits are not used in Part A)."
    )

    models = build_models()
    runnable_names = [name for name in ALL_MODEL_NAMES if name in models]

    fold_results: dict[str, pd.DataFrame] = {}
    oof: dict[str, tuple[pd.Series, pd.Series]] = {}

    for idx, name in enumerate(runnable_names, start=1):
        print(f"\n[{idx}/{len(runnable_names)}] {name}")
        try:
            fold_df, oof_pred, oof_score = cross_validate_model(
                name, models[name], X_train, y_train, seed=seeds_to_run[0]
            )
            for seed in seeds_to_run[1:]:
                extra_df, *_ = cross_validate_model(
                    name, models[name], X_train, y_train, seed=seed
                )
                fold_df = pd.concat([fold_df, extra_df], ignore_index=True)
            fold_results[name] = fold_df
            oof[name] = (oof_pred, oof_score)
            print(
                f"  mean PR-AUC = {fold_df['PR_AUC'].mean():.4f} ± {fold_df['PR_AUC'].std(ddof=1):.4f} | "
                f"mean F1 = {fold_df['F1'].mean():.4f} ± {fold_df['F1'].std(ddof=1):.4f}"
            )
        except Exception as exc:
            print(f"  [error] {name} failed: {type(exc).__name__}: {exc}")

    if not fold_results:
        print("No models produced results.")
        return

    # Save numeric and pretty CSVs before plotting
    numeric, pretty = summarise_cv(fold_results)
    pretty.to_csv(BASELINE_DIR / "baseline_results.csv", index=False)
    numeric.to_csv(BASELINE_DIR / "baseline_results_numeric.csv", index=False)

    print(f"\n{'=' * 70}\nBASELINE CV RESULTS (saved to {BASELINE_DIR.resolve()})\n{'=' * 70}")
    print(pretty.to_string(index=False))

    def step(label, fn):
        try:
            fn()
        except Exception as exc:
            print(f"\n[error] {label} failed: {type(exc).__name__}: {exc}")

    oof_arrays = {
        n: (p.to_numpy(), s.to_numpy() if s.notna().all() else None)
        for n, (p, s) in oof.items()
    }
    step("generalization-gap plot", lambda: plot_generalization_gap(numeric, BASELINE_DIR))
    step("error analysis", lambda: run_evaluation(X_train, y_train, oof_arrays, BASELINE_DIR))
    step("influencing factors", lambda: influencing_factors(X_train, y_train))
    step("slice checks", lambda: check_slices(X_train))
    step("robustness by condition", lambda: robustness_by_slice(X_train, y_train, oof_arrays))

    # Shortlist: best model per family by mean CV PR-AUC
    family_of = {m: f for f, members in FAMILIES.items() for m in members}
    shortlist = (
        numeric.assign(
            Family=numeric["Model"].map(family_of),
            Interpretability=numeric["Model"].map(INTERPRETABILITY),
        )
        .sort_values("PR_AUC_mean", ascending=False)
        .groupby("Family")
        .head(1)
    )
    print("\nSHORTLIST: best model of each family (by PR-AUC)")
    print(
        shortlist[[
            "Family", "Model", "PR_AUC_mean", "PR_AUC_std",
            "F1_mean", "FPR_mean", "Mean_Fold_Time_Sec", "Interpretability",
        ]].round(4).to_string(index=False)
    )
    print(f"\nBaseline outputs saved to {BASELINE_DIR.resolve()}")


# --------------------------------------------------------------------------- #
# Error analysis & diagnostics
# --------------------------------------------------------------------------- #
def error_analysis(preds: dict, y_true, out_dir: Path) -> pd.DataFrame:
    """Confusion matrices + ROC / PR / DET curves + FP/FN table for all models."""
    y_true = np.asarray(y_true)
    names = list(preds)

    ncols = 4
    nrows = (len(names) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.4 * nrows), squeeze=False)
    axes = axes.ravel()
    rows = []
    for ax, name in zip(axes, names):
        y_pred = np.asarray(preds[name][0])
        ConfusionMatrixDisplay.from_predictions(
            y_true, y_pred, labels=[0, 1], display_labels=["legit", "phish"],
            normalize="true", values_format=".3f", cmap="Blues", ax=ax, colorbar=False,
        )
        ax.set_title(name, fontsize=9)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        rows.append({
            "Model": name, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "FPR": fp / (fp + tn), "FNR": fn / (fn + tp),
        })
    for ax in axes[len(names):]:
        ax.axis("off")
    fig.suptitle("Confusion matrices, out-of-fold predictions (row-normalised)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    errors = pd.DataFrame(rows).sort_values("FPR").reset_index(drop=True)
    print("\nERROR COUNTS (out-of-fold, training split)")
    print(errors.round(4).to_string(index=False))

    fig, (ax_roc, ax_pr, ax_det) = plt.subplots(1, 3, figsize=(16, 4.6))
    for name in names:
        score = preds[name][1]
        if score is None:
            continue
        score = np.asarray(score)
        fpr, tpr, _ = roc_curve(y_true, score)
        prec, rec, _ = precision_recall_curve(y_true, score)
        ax_roc.plot(fpr, tpr, label=f"{name} ({roc_auc_score(y_true, score):.4f})")
        ax_pr.plot(rec, prec, label=f"{name} ({average_precision_score(y_true, score):.4f})")
        ax_det.plot(np.clip(fpr, 1e-4, 1), np.clip(1 - tpr, 1e-4, 1), label=name)
    ax_roc.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax_roc.set(title="ROC (AUC)", xlabel="False positive rate", ylabel="True positive rate")
    ax_pr.set(title="Precision-Recall (AP)", xlabel="Recall", ylabel="Precision", ylim=(0.5, 1.01))
    ax_det.set(
        title="DET: lower-left is better", xlabel="False positive rate (log)",
        ylabel="False negative rate (log)", xscale="log", yscale="log",
    )
    for ax in (ax_roc, ax_pr, ax_det):
        ax.grid(alpha=0.25)
    ax_pr.legend(fontsize=7, loc="lower left")
    ax_roc.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "roc_pr_det.png", dpi=150)
    plt.close(fig)
    return errors


def misclassification_profile(name: str, y_true, y_pred, X: pd.DataFrame, out_dir: Path, top_k: int = 10) -> None:
    """Compare feature distributions between errors and correctly classified rows."""
    y_true = pd.Series(np.asarray(y_true), index=X.index)
    y_pred = pd.Series(np.asarray(y_pred), index=X.index)
    std = X.std().replace(0, np.nan)
    pairs = {
        "FP_vs_TN": ((y_pred == 1) & (y_true == 0), (y_pred == 0) & (y_true == 0)),
        "FN_vs_TP": ((y_pred == 0) & (y_true == 1), (y_pred == 1) & (y_true == 1)),
    }
    print(f"\nMISCLASSIFICATION PROFILE: {name}")
    for key, (err_mask, ref_mask) in pairs.items():
        if err_mask.sum() == 0 or ref_mask.sum() == 0:
            print(f"  {key}: no rows in one of the groups")
            continue
        effect = ((X[err_mask].mean() - X[ref_mask].mean()) / std).dropna()
        top = effect.reindex(effect.abs().sort_values(ascending=False).index).head(top_k)
        print(f"  {key}: {int(err_mask.sum())} error rows vs {int(ref_mask.sum())} reference rows")
        print(top.round(3).to_string())


def influencing_factors(X_train, y_train, top_k: int = 10) -> None:
    """Identify top influencing features on CV fold 1."""
    X_fit, y_fit, X_held, y_held = first_fold(X_train, y_train)

    rf = RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=CPU_JOBS).fit(X_fit, y_fit)
    perm = permutation_importance(
        rf, X_held, y_held, scoring="f1", n_repeats=5, random_state=RANDOM_SEED, n_jobs=CPU_JOBS
    )
    rf_top = pd.Series(perm.importances_mean, index=X_train.columns).nlargest(top_k)
    print(f"\nINFLUENCING FACTORS: Random Forest, F1 drop when shuffled (top {top_k})")
    print(rf_top.round(4).to_string())

    lr = make_pipeline(StandardScaler(), LogisticRegression(random_state=RANDOM_SEED))
    lr.fit(X_fit, y_fit)
    coef = pd.Series(lr[-1].coef_[0], index=X_train.columns)
    print(f"\nINFLUENCING FACTORS: Logistic Regression, standardised coefficient (top {top_k})")
    print(coef.reindex(coef.abs().nlargest(top_k).index).round(3).to_string())
    print("\nNote: correlated features share the credit, so one of a near-identical group can look weak.")


def check_slices(X) -> None:
    """Validate slice definitions on X_train."""
    minus1 = (X == -1)

    params_cols = [c for c in X.columns if c.endswith("_params") or c == "params_length"]
    differ = {c: int((minus1[c] != minus1["params_length"]).sum()) for c in params_cols}
    differ = {c: n for c, n in differ.items() if n > 0}
    print(
        f"1. params columns checked: {len(params_cols)}; "
        f"{'all have -1 on exactly the same rows as params_length' if not differ else 'these differ from params_length (rows): ' + str(differ)}"
    )
    print(f"   rows with params_length == -1: {minus1['params_length'].mean():.1%}")

    has_q = X["qty_questionmark_url"].gt(0).map({True: "'?' in URL", False: "no '?' in URL"})
    has_params = minus1["params_length"].map({True: "params_length == -1", False: "params_length != -1"})
    print("\n2. Row shares: params_length vs '?' in the whole URL")
    print(pd.crosstab(has_params, has_q, normalize="index").round(3).to_string())

    print(
        f"\n3. length_url: min = {X['length_url'].min()}, median = {X['length_url'].median()}, "
        f"rows <= 0: {int((X['length_url'] <= 0).sum())}"
    )

    others = [
        c for c in [
            "time_domain_expiration", "time_response", "qty_ip_resolved", "asn_ip",
            "qty_nameservers", "qty_mx_servers", "ttl_hostname",
        ]
        if c in X.columns
    ]
    rows = minus1["time_domain_activation"]
    table = pd.DataFrame({
        "share -1 when activation is -1": minus1.loc[rows, others].mean(),
        "share -1 overall": minus1[others].mean(),
    })
    print(f"\n4. time_domain_activation == -1 in {rows.mean():.1%} of rows. Other columns also -1:")
    print(table.round(3).to_string())


def robustness_by_slice(X_train, y_train, preds: dict) -> None:
    """Out-of-fold F1 and FPR per URL / lookup condition."""
    y_true = pd.Series(np.asarray(y_train), index=X_train.index)
    f1_rows, fpr_rows = {}, {}
    for label, make_mask in SLICES.items():
        try:
            mask = make_mask(X_train)
        except KeyError:
            continue
        if mask.sum() < 50 or y_true[mask].nunique() < 2:
            continue
        key = f"{label} (n={int(mask.sum()):,}, {y_true[mask].mean():.0%} phishing)"
        f1_rows[key], fpr_rows[key] = {}, {}
        for name, (y_pred, _) in preds.items():
            y_pred_s = pd.Series(np.asarray(y_pred), index=X_train.index)
            f1_rows[key][name] = f1_score(y_true[mask], y_pred_s[mask], zero_division=0)
            tn, fp, fn, tp = confusion_matrix(y_true[mask], y_pred_s[mask], labels=[0, 1]).ravel()
            fpr_rows[key][name] = fp / (fp + tn) if (fp + tn) else float("nan")
    print("\nROBUSTNESS BY CONDITION (out-of-fold F1)")
    print(pd.DataFrame(f1_rows).T.round(3).to_string())
    print("\nROBUSTNESS BY CONDITION (out-of-fold FPR)")
    print(pd.DataFrame(fpr_rows).T.round(3).to_string())


def run_evaluation(X_train, y_train, preds: dict, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if preds:
        errors = error_analysis(preds, y_train, out_dir)
        candidates = errors[errors["FNR"] <= 0.10]
        pick = (candidates if not candidates.empty else errors).iloc[0]["Model"]
        misclassification_profile(pick, y_train, preds[pick][0], X_train, out_dir)


if __name__ == "__main__":
    run_baseline(single_seed="--single-seed" in sys.argv[1:])