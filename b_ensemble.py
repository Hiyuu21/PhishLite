"""
b_ensemble.py - Part B Step 10: diversity analysis, Top-5 ensembling
(hard voting, soft voting, weighted blending, logit-space stacking),
and saving fitted artifacts + metadata.json.

Run after b_tuning.py:
    python b_ensemble.py

The held-out test split is NEVER used here.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import average_precision_score, cohen_kappa_score, f1_score, log_loss
from sklearn.model_selection import cross_val_predict

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from b_experiments import all_metrics, make_cv  # noqa: E402
from b_tuning import (  # noqa: E402
    FEATURES_FILE,
    RESULTS_FILE,
    THRESHOLDS,
    get_data,
    params_from_text,
    pipeline_for,
)
from load import CFG, RANDOM_SEED  # noqa: E402

OUT_DIR = Path(CFG["paths"]["final_dir"])
ARTIFACT_DIR = Path(CFG["paths"]["artifacts_dir"])
TOP_K_POOL = 5  # Top-K tuned models by PR-AUC (keeps both LightGBM & Random Forest)

FAMILIES = {
    "Linear / probabilistic": ["Logistic Regression", "LDA"],
    "Distance / geometric": ["k-NN", "SVM"],
    "Tree-based": ["Random Forest", "LightGBM"],
    "Neural network": ["MLP", "TabNet"],
}


def _to_logit(P: np.ndarray) -> np.ndarray:
    """Convert probabilities in [0, 1] to log-odds for sharper tail separation in stacking."""
    clipped = np.clip(np.asarray(P, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


# --------------------------------------------------------------------------- #
# Reusable wrapper saved to artifacts/models.joblib
# --------------------------------------------------------------------------- #
class EnsembleModel:
    """Unified wrapper for hard voting, soft voting, weighted blending, and logit stacking."""

    def __init__(
        self,
        method: str,
        base_names: list[str],
        base_models: list,
        feature_names: list[str],
        threshold: float = 0.5,
        weights: np.ndarray | None = None,
        meta_model=None,
    ):
        self.method = method
        self.base_names = base_names
        self.base_models = base_models
        self.feature_names = feature_names
        self.threshold = float(threshold)
        self.weights = None if weights is None else np.asarray(weights, dtype=float)
        self.meta_model = meta_model

    def _base_matrix(self, X) -> np.ndarray:
        cols = [m.predict_proba(X)[:, 1] for m in self.base_models]
        return np.column_stack(cols)

    def individual_probas(self, X) -> dict[str, np.ndarray]:
        """Return each base model's phishing probability (used by the Streamlit GUI)."""
        return {name: m.predict_proba(X)[:, 1] for name, m in zip(self.base_names, self.base_models)}

    def predict_proba(self, X) -> np.ndarray:
        P = self._base_matrix(X)
        if self.method == "hard":
            p = (P >= 0.5).mean(axis=1)
        elif self.method == "soft":
            p = P.mean(axis=1)
        elif self.method == "weighted":
            p = P @ self.weights
        elif self.method == "stacking":
            p = self.meta_model.predict_proba(_to_logit(P))[:, 1]
        else:
            raise ValueError(f"Unknown ensemble method: {self.method}")
        p = np.clip(p, 0.0, 1.0)
        return np.column_stack([1.0 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def prob_pipeline(name: str, params: dict | None = None):
    """Build a tuned pipeline guaranteed to support predict_proba."""
    pipe = pipeline_for(name, params)
    if not hasattr(pipe, "predict_proba"):
        return CalibratedClassifierCV(pipe, method="sigmoid", cv=3)
    return pipe


def load_candidate_pool(top_k: int = TOP_K_POOL) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read tuning_results.csv, sort by Tuned_PR_AUC, and pick the Top-K candidate pool."""
    if not RESULTS_FILE.exists():
        sys.exit(f"{RESULTS_FILE} not found. Run b_tuning.py first.")
    df = pd.read_csv(RESULTS_FILE)
    family_of = {m: f for f, members in FAMILIES.items() for m in members}
    df["Family"] = df["Model"].map(family_of)
    df = df.sort_values("Tuned_PR_AUC", ascending=False).reset_index(drop=True)

    pool = df.head(min(top_k, len(df))).copy()
    if len(pool) < 2:
        sys.exit("Need at least 2 tuned models in tuning_results.csv to build ensembles.")
    return df, pool


def fit_blend_weights(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Find non-negative weights summing to 1 that minimize log-loss on probability matrix P."""
    k = P.shape[1]

    def loss(w):
        pred = np.clip(P @ w, 1e-7, 1.0 - 1e-7)
        return log_loss(y, pred)

    res = minimize(
        loss,
        x0=np.full(k, 1.0 / k),
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        method="SLSQP",
    )
    return res.x if res.success else np.full(k, 1.0 / k)


def make_meta_learner() -> LogisticRegressionCV:
    """Regularized L2 Logistic Regression meta-learner operating in log-odds space."""
    return LogisticRegressionCV(
        Cs=10,
        cv=3,
        scoring="neg_log_loss",
        max_iter=1000,
        random_state=RANDOM_SEED,
    )


def tune_threshold(y_true, proba: np.ndarray) -> float:
    """Pick the probability threshold in THRESHOLDS that maximizes F1 on OOF predictions."""
    scores = {float(t): all_metrics(y_true, proba, float(t))["F1"] for t in THRESHOLDS}
    return max(scores, key=scores.get)


def _eval_oof(y_arr: np.ndarray, score: np.ndarray, splits: list, threshold: float = 0.5) -> dict:
    """Compute pooled OOF metrics + LogLoss + fold-level PR-AUC & F1 standard deviations."""
    m = all_metrics(y_arr, score, threshold=threshold)
    m["LogLoss"] = float(log_loss(y_arr, np.clip(score, 1e-7, 1.0 - 1e-7)))
    fold_pr = [average_precision_score(y_arr[te], score[te]) for _, te in splits]
    fold_f1 = [f1_score(y_arr[te], (score[te] >= threshold).astype(int), zero_division=0) for _, te in splits]
    m["PR_AUC_std"] = float(np.std(fold_pr, ddof=1))
    m["F1_std"] = float(np.std(fold_f1, ddof=1))
    return m


# --------------------------------------------------------------------------- #
# Diversity analysis (error correlation + Cohen's Kappa)
# --------------------------------------------------------------------------- #
def diversity_analysis(oof_df: pd.DataFrame, y_true: pd.Series, out_dir: Path) -> None:
    names = list(oof_df.columns)
    y_arr = np.asarray(y_true)
    preds = (oof_df >= 0.5).astype(int)
    errors = preds.ne(y_arr, axis=0).astype(int)

    err_corr = errors.corr().fillna(0.0)
    kappa = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            kappa.loc[a, b] = cohen_kappa_score(preds[a], preds[b])

    print("\nDIVERSITY CHECK: Error correlation (lower = more complementary mistakes)")
    print(err_corr.round(4).to_string())
    print("\nDIVERSITY CHECK: Cohen's Kappa agreement (lower = higher diversity)")
    print(kappa.round(4).to_string())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, mat, title, vmin in [
        (ax1, err_corr, "Error correlation (lower = more diverse)", 0.0),
        (ax2, kappa, "Cohen's Kappa (lower = more diverse)", 0.5),
    ]:
        im = ax.imshow(mat.to_numpy(), cmap="Blues", vmin=vmin, vmax=1.0)
        ax.set_xticks(range(len(names)), names, rotation=25, ha="right", fontsize=8)
        ax.set_yticks(range(len(names)), names, fontsize=8)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{mat.iloc[i, j]:.3f}", ha="center", va="center", fontsize=8)
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_dir / "diversity_heatmap.png", dpi=150)
    plt.close(fig)
    print(f"Saved diversity plot -> {out_dir / 'diversity_heatmap.png'}")


# --------------------------------------------------------------------------- #
# Evaluate all combinations x 4 strategies + single-model benchmark
# --------------------------------------------------------------------------- #
def evaluate_combinations(oof_df: pd.DataFrame, y_train: pd.Series) -> tuple[pd.DataFrame, dict]:
    names = list(oof_df.columns)
    y_arr = np.asarray(y_train)
    splits = list(make_cv().split(oof_df, y_arr))

    rows = []
    oof_store: dict[tuple[str, tuple[str, ...]], np.ndarray] = {}

    # Single-model OOF benchmarks on the exact same splits
    for name in names:
        s = oof_df[name].to_numpy()
        rows.append({"Method": "single", "Size": 1, "Models": name, **_eval_oof(y_arr, s, splits)})
        oof_store[("single", (name,))] = s

    combos = [c for r in range(2, len(names) + 1) for c in itertools.combinations(names, r)]
    print(f"\nEvaluating {len(combos)} combinations x 4 methods ({len(combos) * 4} ensembles) on OOF predictions...")

    for combo in combos:
        P = oof_df[list(combo)].to_numpy()
        label = " + ".join(combo)

        # 1. Hard voting (majority class; tie >= 0.5 goes to phishing)
        hard_score = (P >= 0.5).mean(axis=1)
        rows.append({"Method": "hard", "Size": len(combo), "Models": label, **_eval_oof(y_arr, hard_score, splits)})
        oof_store[("hard", combo)] = hard_score

        # 2. Soft voting (equal probability average)
        soft_score = P.mean(axis=1)
        rows.append({"Method": "soft", "Size": len(combo), "Models": label, **_eval_oof(y_arr, soft_score, splits)})
        oof_store[("soft", combo)] = soft_score

        # 3. Weighted blending (SLSQP minimizing log-loss inside each CV fold -> zero leakage)
        blend_oof = np.zeros(len(y_arr), dtype=float)
        for tr, te in splits:
            w = fit_blend_weights(P[tr], y_arr[tr])
            blend_oof[te] = P[te] @ w
        rows.append({"Method": "weighted", "Size": len(combo), "Models": label, **_eval_oof(y_arr, blend_oof, splits)})
        oof_store[("weighted", combo)] = blend_oof

        # 4. Logit-space Stacking (regularized LogisticRegressionCV via OOF CV -> zero leakage)
        Z = _to_logit(P)
        stack_oof = cross_val_predict(make_meta_learner(), Z, y_arr, cv=make_cv(), method="predict_proba")[:, 1]
        rows.append({"Method": "stacking", "Size": len(combo), "Models": label, **_eval_oof(y_arr, stack_oof, splits)})
        oof_store[("stacking", combo)] = stack_oof

    results = (
        pd.DataFrame(rows)
        .sort_values(["PR_AUC", "LogLoss"], ascending=[False, True])
        .reset_index(drop=True)
    )
    return results, oof_store


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def run_ensemble() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_val, y_val = get_data()
    feature_names = list(X_train.columns)
    all_tuned, pool = load_candidate_pool(TOP_K_POOL)

    print(f"TOP-{len(pool)} CANDIDATE POOL (from {RESULTS_FILE}, ranked by Tuned_PR_AUC):")
    print(pool[["Family", "Model", "Tuned_PR_AUC", "Tuned_F1", "Tuned_LogLoss", "Threshold"]].round(4).to_string(index=False))

    # 1. Generate 5-fold OOF probabilities for the candidate pool
    oof_dict = {}
    params_by_name = {}
    for _, row in pool.iterrows():
        name = row["Model"]
        params = params_from_text(row["Best_params"])
        params_by_name[name] = params
        print(f"  computing 5-fold OOF probabilities for {name} ...")
        pipe = prob_pipeline(name, params)
        oof_dict[name] = cross_val_predict(pipe, X_train, y_train, cv=make_cv(), method="predict_proba")[:, 1]

    oof_df = pd.DataFrame(oof_dict, index=X_train.index)
    diversity_analysis(oof_df, y_train, OUT_DIR)

    # 2. Evaluate all combinations x 4 strategies + single-model benchmarks
    results, oof_store = evaluate_combinations(oof_df, y_train)
    results.to_csv(OUT_DIR / "ensemble_results.csv", index=False)

    display_cols = ["Method", "Size", "Models", "PR_AUC", "PR_AUC_std", "LogLoss", "F1", "FPR", "MCC"]
    print(f"\nTOP 12 CANDIDATES (saved full table -> {OUT_DIR / 'ensemble_results.csv'})")
    print(results[display_cols].head(12).round(4).to_string(index=False))

    # 3. Pick winning ensemble (excluding single-model benchmark rows) & compare vs best single
    ens_only = results[results["Method"] != "single"].reset_index(drop=True)
    single_best = results[results["Method"] == "single"].iloc[0]
    winner = ens_only.iloc[0]

    win_method = winner["Method"]
    win_combo = tuple(winner["Models"].split(" + "))
    win_oof = oof_store[(win_method, win_combo)]
    win_threshold = 0.5 if win_method == "hard" else tune_threshold(y_train, win_oof)

    print(
        f"\nWINNING ENSEMBLE: {win_method.upper()} ({' + '.join(win_combo)}) | threshold={win_threshold}\n"
        f"  vs. Best Single ({single_best['Models']}): "
        f"PR-AUC {winner['PR_AUC'] - single_best['PR_AUC']:+.4f} | "
        f"LogLoss {winner['LogLoss'] - single_best['LogLoss']:+.4f} | "
        f"F1 {winner['F1'] - single_best['F1']:+.4f} | "
        f"PR-AUC std {winner['PR_AUC_std'] - single_best['PR_AUC_std']:+.4f}"
    )

    # 4. Fit winning ensemble base models on full X_train
    print("Fitting final base models on full X_train ...")
    fitted_bases = [prob_pipeline(n, params_by_name[n]).fit(X_train, y_train) for n in win_combo]

    P_win_oof = oof_df[list(win_combo)].to_numpy()
    weights = fit_blend_weights(P_win_oof, np.asarray(y_train)) if win_method == "weighted" else None
    meta_model = (
        make_meta_learner().fit(_to_logit(P_win_oof), y_train)
        if win_method == "stacking"
        else None
    )
    if weights is not None:
        print("  learned blend weights:", {n: round(float(w), 4) for n, w in zip(win_combo, weights)})
    if meta_model is not None:
        print(
            "  learned logit-stacking coefs:",
            {n: round(float(c), 4) for n, c in zip(win_combo, meta_model.coef_[0])},
            f"| C={float(meta_model.C_[0]):.4g}",
        )

    ensemble = EnsembleModel(
        method=win_method,
        base_names=list(win_combo),
        base_models=fitted_bases,
        feature_names=feature_names,
        threshold=win_threshold,
        weights=weights,
        meta_model=meta_model,
    )

    # 5. One validation check on X_val
    val_proba = ensemble.predict_proba(X_val)[:, 1]
    val_metrics = all_metrics(y_val, val_proba, threshold=win_threshold)
    val_metrics["LogLoss"] = float(log_loss(y_val, np.clip(val_proba, 1e-7, 1.0 - 1e-7)))
    print("Validation check (winning ensemble):", {k: round(v, 4) for k, v in val_metrics.items()})

    # 6. Fit & save Baseline (default) and Best Tuned Single model for b_evaluation.py
    best_row = all_tuned.iloc[0]
    best_single_name = best_row["Model"]
    best_single_params = params_from_text(best_row["Best_params"])
    best_single_thresh = 0.5 if pd.isna(best_row["Threshold"]) else float(best_row["Threshold"])

    print(f"Fitting baseline & tuned single models ({best_single_name}) on full X_train ...")
    baseline_model = prob_pipeline(best_single_name, params=None).fit(X_train, y_train)
    tuned_model = prob_pipeline(best_single_name, params=best_single_params).fit(X_train, y_train)

    metadata = {
        "features_file": str(FEATURES_FILE),
        "feature_names": feature_names,
        "best_single_model": best_single_name,
        "best_single_params": best_single_params,
        "best_single_threshold": best_single_thresh,
        "candidate_pool": pool[["Family", "Model", "Tuned_PR_AUC", "Tuned_F1"]].to_dict(orient="records"),
        "ensemble_method": win_method,
        "ensemble_models": list(win_combo),
        "ensemble_threshold": win_threshold,
        "ensemble_weights": None if weights is None else [round(float(w), 4) for w in weights],
        "ensemble_oof_metrics": {
            "PR_AUC": round(float(winner["PR_AUC"]), 4),
            "LogLoss": round(float(winner["LogLoss"]), 4),
            "F1": round(float(winner["F1"]), 4),
            "FPR": round(float(winner["FPR"]), 4),
            "MCC": round(float(winner["MCC"]), 4),
        },
        "ensemble_val_metrics": {k: round(float(v), 4) for k, v in val_metrics.items()},
    }
    bundle = {
        "baseline": baseline_model,
        "tuned": tuned_model,
        "ensemble": ensemble,
        "meta": metadata,
    }
    joblib.dump(bundle, ARTIFACT_DIR / "models.joblib")
    (ARTIFACT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nSaved models -> {(ARTIFACT_DIR / 'models.joblib').resolve()}")
    print(f"Saved metadata -> {(ARTIFACT_DIR / 'metadata.json').resolve()}")


if __name__ == "__main__":
    run_ensemble()