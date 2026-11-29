"""
b_tuning.py - Optuna hyperparameter tuning (v2) with subsampling, fixed-patience
early stopping, full-data 5-fold confirmation, threshold tuning, and bias-variance curves.

Usage:
    python b_tuning.py                     # tune all 8 models (full budget)
    python b_tuning.py --quick             # fast demo run (halved rows, <=12 trials, 8 min timeout)
    python b_tuning.py svm mlp             # tune only specific models
    python b_tuning.py --curves            # plot untuned vs. tuned bias-variance curves

Model names: lr, lda, knn, svm, rf, lgb, mlp, tn

ASSUMPTIONS & DESIGN NOTES (stated upfront for demo clarity):
1. Strict train-only isolation: get_data() still returns (X_train, y_train, X_val, y_val) so
   b_ensemble.py stays 100% compatible, but this script NEVER reads X_val, y_val, or X_test.
   Consequently, Val_* columns are omitted from reports/tuning_v2/tuning_results.csv.
2. Backward compatibility: TabNetSklearn keeps its exact class name and default arguments so
   existing joblib artifacts (app.py) unpickle cleanly. Best_params stores pure JSON-safe
   values loadable by params_from_text() and pipeline_for(name, params).
3. Output isolation: all v2 outputs go to reports/tuning_v2/ so reports/tuning/tuning_results.csv
   is never overwritten. (Note: b_ensemble.py imports RESULTS_FILE from this module.)
4. Optuna pruning sign: our study maximizes PR-AUC, while early stopping tracks validation
   log-loss (lower is better). We report NEGATIVE smoothed log-loss to Optuna so MedianPruner
   correctly prunes high-loss (bad) trials instead of low-loss (good) trials.
5. scikit-learn >= 1.8 LogisticRegression: newer sklearn deprecates `penalty=` in favor of
   `l1_ratio=` (0.0=L2, 1.0=L1, 0<r<1=elasticnet). We map penalty -> l1_ratio automatically
   when sklearn >= 1.8 while still recording the categorical option for option_comparison.csv.
6. TabNet early stopping deviation: unlike RF/MLP/LGBM where all folds step together in one
   loop, TabNet uses its built-in per-fold early stopping (patience=20, max_epochs=150) on each
   fold's validation split, and we record the median best epoch across folds.
7. Random Forest warm-up: warm_start adds 25 trees per step with patience=4 steps (100 trees)
   and a warm-up of min_steps=2 (50 trees) before patience starts counting, up to 500 trees.
8. LightGBM GOSS support: tested once via a tiny 2-tree smoke fit; included only if supported
   cleanly by the installed LightGBM build (forcing subsample=1.0 when boosting_type="goss").
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from b_experiments import all_metrics, build, false_positive_rate, make_cv
from load import CFG, RANDOM_SEED, load_dataset, train_val_test  # noqa: F401

warnings.filterwarnings("ignore", category=ConvergenceWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

# --------------------------------------------------------------------------- #
# SETTINGS (config-driven via config.yaml)
# --------------------------------------------------------------------------- #
FEATURES_FILE = CFG["paths"]["features_final"]
OUT_DIR = Path(CFG["paths"]["tuning_dir"])
RESULTS_FILE = OUT_DIR / "tuning_results.csv"

ORDER = [
    "Logistic Regression", "LDA", "k-NN", "SVM",
    "Random Forest", "LightGBM", "MLP", "TabNet",
]

ROWS_SEARCH = dict(CFG["tuning"]["rows_search"])
TRIAL_BUDGET = {k: int(v) for k, v in CFG["tuning"]["trial_budget"].items()}
TIMEOUT_SEC = {k: int(v) for k, v in CFG["tuning"]["timeout_sec"].items()}

ALIASES = {
    "lr": "Logistic Regression",
    "lda": "LDA",
    "knn": "k-NN",
    "svm": "SVM",
    "rf": "Random Forest",
    "lgb": "LightGBM",
    "mlp": "MLP",
    "tn": "TabNet",
}

N_STARTUP_TRIALS = int(CFG["tuning"]["n_startup_trials"])
STAGNATION_PATIENCE = int(CFG["tuning"]["stagnation_patience"])
SEARCH_FOLDS = int(CFG["cv"]["search_folds"])
CONFIRM_FOLDS = int(CFG["cv"]["confirm_folds"])
EARLY_STOP_TOL = float(CFG["tuning"]["early_stop_tol"])

THRESHOLDS = np.unique(np.concatenate([
    np.round(np.arange(0.05, 0.96, 0.05), 2),
    np.logspace(-6, -1, 11),
    1 - np.logspace(-6, -1, 11),
]))

# Numeric search bounds used to warn if the winning parameter sits at an edge.
NUMERIC_BOUNDS = {
    "Logistic Regression": {"C": (1e-4, 1e6), "l1_ratio": (0.1, 0.9)},
    "LDA": {"shrinkage": (0.01, 1.0)},
    "k-NN": {"n_neighbors": (1, 50)},
    "SVM": {"C": (1e-2, 1e4), "gamma": (1e-4, 1.0), "degree": (2, 3)},
    "Random Forest": {"min_samples_leaf": (1, 10)},
    "LightGBM": {
        "learning_rate": (0.01, 0.2), "num_leaves": (15, 511),
        "min_child_samples": (5, 100), "subsample": (0.5, 1.0),
        "colsample_bytree": (0.5, 1.0), "reg_alpha": (1e-8, 10.0),
        "reg_lambda": (1e-8, 10.0),
    },
    "MLP": {"alpha": (1e-6, 1e-1), "momentum": (0.0, 0.95)},
    "TabNet": {
        "n_steps": (2, 6), "gamma": (1.0, 2.0),
        "lambda_sparse": (1e-6, 1e-2), "weight_decay": (1e-6, 1e-2),
        "momentum": (0.0, 0.95), "n_d": (16, 256)
    },
}

_SKLEARN_VER = tuple(int(p) for p in sklearn.__version__.split(".")[:2])
_TOLD = set()
_GOSS_OK = None


# --------------------------------------------------------------------------- #
# TabNet scikit-learn wrapper (same class name for app.py joblib unpickling)
# --------------------------------------------------------------------------- #
class TabNetSklearn(ClassifierMixin, BaseEstimator):
    """Scikit-learn wrapper around pytorch-tabnet supporting Adam, AdamW, and SGD.

    When eval_set is provided (inside CV), TabNet uses that fold's validation split
    for early stopping. When eval_set is None (final fit in b_ensemble.py), it holds
    out 10% of the training rows internally so nothing leaks.
    """

    def __init__(
        self,
        n_d=16,
        n_steps=3,
        gamma=1.3,
        lambda_sparse=1e-3,
        lr=0.02,
        optimizer="Adam",
        weight_decay=0.0,
        momentum=0.9,
        mask_type="sparsemax",
        batch_size=1024,
        max_epochs=150,
        patience=20,
        seed=RANDOM_SEED,
    ):
        self.n_d = n_d
        self.n_steps = n_steps
        self.gamma = gamma
        self.lambda_sparse = lambda_sparse
        self.lr = lr
        self.optimizer = optimizer
        self.weight_decay = weight_decay
        self.momentum = momentum
        self.mask_type = mask_type
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.seed = seed

    def _build_optimizer(self):
        import torch
        name = str(self.optimizer)
        if name == "Adam":
            return torch.optim.Adam, {"lr": float(self.lr)}
        if name == "AdamW":
            return torch.optim.AdamW, {"lr": float(self.lr), "weight_decay": float(self.weight_decay)}
        if name == "SGD":
            return torch.optim.SGD, {"lr": float(self.lr), "momentum": float(self.momentum)}
        raise ValueError(f"Unsupported TabNet optimizer: {self.optimizer}")

    def fit(self, X, y, eval_set=None):
        from pytorch_tabnet.tab_model import TabNetClassifier

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        if eval_set is None:
            X_fit, X_stop, y_fit, y_stop = train_test_split(
                X, y, test_size=0.1, stratify=y, random_state=self.seed
            )
        else:
            X_fit, y_fit = X, y
            X_stop = np.asarray(eval_set[0], dtype=np.float32)
            y_stop = np.asarray(eval_set[1], dtype=np.int64)

        opt_fn, opt_params = self._build_optimizer()
        # Guard batch_size so small quick-mode folds never fail inside TabNet.
        eff_bs = min(int(self.batch_size), max(64, len(X_fit) // 2))
        eff_vbs = min(128, eff_bs)

        self.model_ = TabNetClassifier(
            n_d=int(self.n_d),
            n_a=int(self.n_d),
            n_steps=int(self.n_steps),
            gamma=float(self.gamma),
            lambda_sparse=float(self.lambda_sparse),
            optimizer_fn=opt_fn,
            optimizer_params=opt_params,
            mask_type=str(self.mask_type),
            seed=int(self.seed),
            device_name=TORCH_DEVICE,
            verbose=0,
        )
        self.model_.fit(
            X_fit,
            y_fit,
            eval_set=[(X_stop, y_stop)],
            eval_metric=["logloss"],
            max_epochs=int(self.max_epochs),
            patience=int(self.patience),
            batch_size=eff_bs,
            virtual_batch_size=eff_vbs,
        )
        self.best_epoch_ = int(getattr(self.model_, "best_epoch", 0)) + 1
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, dtype=np.float32))

    def predict(self, X):
        return self.model_.predict(np.asarray(X, dtype=np.float32))


# --------------------------------------------------------------------------- #
# Wrapping MLP and TabNet into GPU parallelization if cuda available
# --------------------------------------------------------------------------- #

CPU_JOBS = max(1, (os.cpu_count() or 2) - 2)

def detect_torch_device() -> str:
    """Use CUDA for PyTorch models (MLP, TabNet) when available; else fall back to CPU."""
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        torch.set_num_threads(CPU_JOBS)
    except ImportError:
        pass
    return "cpu"

TORCH_DEVICE = detect_torch_device()
print(f"Hardware -> PyTorch device: {TORCH_DEVICE} | CPU fallback workers: {CPU_JOBS}")


class MLPSklearn(ClassifierMixin, BaseEstimator):
    """GPU-accelerated PyTorch MLP with the same parameter names as sklearn's MLPClassifier.
    Supports 1-epoch partial_fit() for the fixed-patience CV loop and full fit() for b_ensemble.py."""

    def __init__(
        self,
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=256,
        learning_rate_init=1e-3,
        momentum=0.9,
        nesterovs_momentum=True,
        max_iter=200,
        early_stopping=False,
        random_state=RANDOM_SEED,
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.solver = solver
        self.alpha = alpha
        self.batch_size = batch_size
        self.learning_rate_init = learning_rate_init
        self.momentum = momentum
        self.nesterovs_momentum = nesterovs_momentum
        self.max_iter = max_iter
        self.early_stopping = early_stopping
        self.random_state = random_state

    def _init_net(self, in_features: int):
        import torch
        import torch.nn as nn

        dev = torch.device(TORCH_DEVICE)
        torch.manual_seed(int(self.random_state))
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(int(self.random_state))

        act_cls = nn.ReLU if self.activation == "relu" else nn.Tanh
        sizes = self.hidden_layer_sizes
        if isinstance(sizes, int):
            sizes = (sizes,)

        layers = []
        prev = in_features
        for h in sizes:
            layers.extend([nn.Linear(prev, int(h)), act_cls()])
            prev = int(h)
        layers.append(nn.Linear(prev, 1))

        self.net_ = nn.Sequential(*layers).to(dev)
        self.loss_fn_ = nn.BCEWithLogitsLoss()
        self.rng_ = torch.Generator(device=dev).manual_seed(int(self.random_state))

        if self.solver == "adam":
            self.opt_ = torch.optim.Adam(
                self.net_.parameters(),
                lr=float(self.learning_rate_init),
                weight_decay=float(self.alpha),
            )
        else:
            # PyTorch raises an error if nesterov=True when momentum == 0.0
            mom = float(self.momentum)
            self.opt_ = torch.optim.SGD(
                self.net_.parameters(),
                lr=float(self.learning_rate_init),
                momentum=mom,
                nesterov=bool(self.nesterovs_momentum and mom > 0.0),
                weight_decay=float(self.alpha),
            )
        self.classes_ = np.array([0, 1])

    def _train_one_epoch(self, X_t, y_t):
        import torch

        self.net_.train()
        n = X_t.shape[0]
        bs = min(int(self.batch_size), n)
        perm = torch.randperm(n, generator=self.rng_, device=X_t.device)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            self.opt_.zero_grad(set_to_none=True)
            loss = self.loss_fn_(self.net_(X_t[idx]).squeeze(-1), y_t[idx])
            loss.backward()
            self.opt_.step()

    def partial_fit(self, X, y, classes=None):
        """Run exactly 1 epoch. Accepts either NumPy arrays or pre-loaded GPU tensors."""
        import torch

        dev = torch.device(TORCH_DEVICE)
        X_t = X if isinstance(X, torch.Tensor) else torch.as_tensor(np.asarray(X, dtype=np.float32), device=dev)
        y_t = y if isinstance(y, torch.Tensor) else torch.as_tensor(np.asarray(y, dtype=np.float32), device=dev)
        if not hasattr(self, "net_"):
            self._init_net(X_t.shape[1])
        self._train_one_epoch(X_t, y_t)
        return self

    def fit(self, X, y):
        """Full training for max_iter epochs (used in scan_threshold, b_ensemble.py, app.py)."""
        import torch

        if hasattr(self, "net_"):
            del self.net_
        dev = torch.device(TORCH_DEVICE)
        # Transfer data to GPU once instead of every epoch
        X_t = torch.as_tensor(np.asarray(X, dtype=np.float32), device=dev)
        y_t = torch.as_tensor(np.asarray(y, dtype=np.float32), device=dev)
        self._init_net(X_t.shape[1])
        for _ in range(int(self.max_iter)):
            self._train_one_epoch(X_t, y_t)
        return self

    def predict_proba(self, X):
        import torch

        dev = next(self.net_.parameters()).device
        self.net_.eval()
        X_t = X if isinstance(X, torch.Tensor) else torch.as_tensor(np.asarray(X, dtype=np.float32), device=dev)
        with torch.no_grad():
            p1 = torch.sigmoid(self.net_(X_t).squeeze(-1)).cpu().numpy()
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# --------------------------------------------------------------------------- #
# Model registry & compatibility helpers (reused by b_ensemble.py and app.py)
# --------------------------------------------------------------------------- #
def make_models():
    """Fresh default models. LightGBM and TabNet are included only if installed."""
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
        "LDA": LinearDiscriminantAnalysis(),
        "k-NN": KNeighborsClassifier(n_jobs=CPU_JOBS),
        "SVM": SVC(random_state=RANDOM_SEED, probability=True, max_iter=25000),
        "Random Forest": RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=CPU_JOBS),
        "MLP": MLPSklearn(max_iter=200, random_state=RANDOM_SEED),
    }
    for module, name, make in [
        ("lightgbm", "LightGBM", lambda: __import__("lightgbm").LGBMClassifier(
            random_state=RANDOM_SEED, verbosity=-1, n_jobs=CPU_JOBS)),
        ("pytorch_tabnet", "TabNet", lambda: TabNetSklearn()),
    ]:
        if importlib.util.find_spec(module):
            models[name] = make()
        elif name not in _TOLD:
            _TOLD.add(name)
            print(f"[skip] {name} is not installed (module '{module}')")
    return {name: models[name] for name in ORDER if name in models}


def slug(text: str) -> str:
    return text.lower().replace("-", "").replace(" ", "_")


def pick_models(args: list[str]) -> list[str]:
    """Resolve model names or short aliases from CLI args, or return all available."""
    available = list(make_models())
    raw = [a for a in args if not a.startswith("--")]
    if not raw:
        return available

    lookup = {slug(n): n for n in available}
    lookup.update({k: v for k, v in ALIASES.items() if v in available})

    chosen = []
    for a in raw:
        key = slug(a)
        if key not in lookup:
            sys.exit(f"Unknown model '{a}'. Available: {', '.join(sorted(lookup))}")
        chosen.append(lookup[key])
    return chosen


def get_data():
    """Reuse load.py and restrict to reports/features_final.txt.
    Returns (X_train, y_train, X_val, y_val) for b_ensemble.py compatibility;
    this tuning script ONLY uses X_train and y_train."""
    df = load_dataset()
    X_train, X_val, _, y_train, y_val, _ = train_val_test(df, seed=RANDOM_SEED)
    if not Path(FEATURES_FILE).exists():
        sys.exit(f"{FEATURES_FILE} not found. Run b_experiments.py reduction first.")
    columns = Path(FEATURES_FILE).read_text().split()
    X_tr = X_train[columns]
    X_va = X_val[columns]
    print(f"Loaded {X_tr.shape[1]} features from {FEATURES_FILE} (train rows: {len(X_tr):,})")
    assert X_tr.shape[1] == len(columns), (
        f"Feature count mismatch: got {X_tr.shape[1]}, expected {len(columns)}"
    )
    return X_tr, y_train, X_va, y_val


def with_prefix(pipeline, params: dict) -> dict:
    """Prefix estimator parameter names with '<last_step>__' for sklearn pipelines."""
    step = pipeline.steps[-1][0]
    return {f"{step}__{k}": v for k, v in params.items()}


def param_name(pipeline, name: str) -> str:
    return f"{pipeline.steps[-1][0]}__{name}"


def pipeline_for(name: str, params: dict | None = None):
    """Build the exact preprocessing + model pipeline from b_experiments.py."""
    pipeline = build(make_models()[name])
    if params:
        pipeline.set_params(**with_prefix(pipeline, params))
    return pipeline


def params_from_text(text: str) -> dict:
    """Parse JSON Best_params back to a Python dict (lists -> tuples for sklearn)."""
    return {k: tuple(v) if isinstance(v, list) else v for k, v in json.loads(text).items()}


def _to_native(obj):
    """Convert numpy scalars/tuples so JSON serialization never produces stringified numbers."""
    if isinstance(obj, dict):
        return {k: _to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_native(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def save_row(path: Path, row: dict) -> None:
    """Add or replace one model's row in a CSV so interrupted runs can resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        key_col = table.columns[0]
        table = pd.concat([old[old[key_col] != row[key_col]], table], ignore_index=True)
    table.to_csv(path, index=False)


# --------------------------------------------------------------------------- #
# Metric & fixed-patience early-stopping helpers
# --------------------------------------------------------------------------- #
def _clip_proba(p: np.ndarray) -> np.ndarray:
    """Clip probabilities to [1e-7, 1 - 1e-7] before log-loss so log(0) never occurs."""
    return np.clip(np.asarray(p, dtype=float), 1e-7, 1.0 - 1e-7)


def _fold_metrics(y_true, score: np.ndarray, is_proba: bool) -> dict:
    """Compute all 6 metrics for one fold at the standard threshold (0.5 or 0.0 for SVM)."""
    y_arr = np.asarray(y_true)
    thresh = 0.5 if is_proba else 0.0
    pred = (score >= thresh).astype(int)
    ll = float(log_loss(y_arr, _clip_proba(score))) if is_proba else float("nan")
    return {
        "PR_AUC": float(average_precision_score(y_arr, score)),
        "LogLoss": ll,
        "F1": float(f1_score(y_arr, pred, zero_division=0)),
        "FPR": float(false_positive_rate(y_arr, pred)),
        "ROC_AUC": float(roc_auc_score(y_arr, score)),
        "MCC": float(matthews_corrcoef(y_arr, pred)),
    }


def _aggregate_folds(fold_list: list[dict]) -> dict:
    """Mean of every metric across folds + fold standard deviation of PR-AUC and F1."""
    df = pd.DataFrame(fold_list)
    out = {col: float(df[col].mean()) for col in df.columns}
    out["PR_AUC_std"] = float(df["PR_AUC"].std(ddof=1)) if len(df) > 1 else 0.0
    out["F1_std"] = float(df["F1"].std(ddof=1)) if len(df) > 1 else 0.0
    return out


class EarlyStopTracker:
    """Fixed-patience early stopper on 3-step moving-average validation log-loss.

    All folds advance together; after `min_steps` warm-up steps, training stops once
    the 3-step moving average fails to improve by at least `tol` for `patience` steps.
    """

    def __init__(self, min_steps: int, patience: int, tol: float = EARLY_STOP_TOL, ma_window: int = 3):
        self.min_steps = min_steps
        self.patience = patience
        self.tol = tol
        self.ma_window = ma_window
        self.raw_losses: list[float] = []
        self.best_ma = float("inf")
        self.best_step = 0
        self.no_improve = 0

    def update(self, step: int, mean_val_logloss: float) -> tuple[float, bool, bool]:
        self.raw_losses.append(float(mean_val_logloss))
        window = self.raw_losses[-self.ma_window:]
        ma = float(np.mean(window))

        is_best = False
        if self.best_step == 0 or (self.best_ma - ma) >= self.tol:
            self.best_ma = ma
            self.best_step = step
            self.no_improve = 0
            is_best = True
        elif step >= self.min_steps:
            self.no_improve += 1

        should_stop = (step >= self.min_steps) and (self.no_improve >= self.patience)
        return ma, is_best, should_stop


class StagnationCallback:
    """Stop an Optuna study after `patience` consecutive non-improving trials past startup."""

    def __init__(self, startup_trials: int = N_STARTUP_TRIALS, patience: int = STAGNATION_PATIENCE):
        self.startup_trials = startup_trials
        self.patience = patience
        self.best_value = -float("inf")
        self.no_improve = 0

    def __call__(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        val = trial.value if trial.state == optuna.trial.TrialState.COMPLETE else None
        if val is not None and val > self.best_value + 1e-12:
            self.best_value = val
            self.no_improve = 0
            return
        # Only start counting stagnation after the initial random startup trials.
        if trial.number + 1 > self.startup_trials:
            self.no_improve += 1
            if self.no_improve >= self.patience:
                print(f"   [stagnation] No improvement for {self.patience} trials after startup -> stopping.")
                study.stop()


# --------------------------------------------------------------------------- #
# Conditional Optuna search spaces (with sklearn >= 1.8 LR & LightGBM GOSS)
# --------------------------------------------------------------------------- #
def _lgbm_supports_goss() -> bool:
    """Test once whether the installed LightGBM supports boosting_type='goss' cleanly."""
    global _GOSS_OK
    if _GOSS_OK is not None:
        return _GOSS_OK
    try:
        from lightgbm import LGBMClassifier
        rng = np.random.default_rng(RANDOM_SEED)
        X_tmp = rng.normal(size=(40, 4))
        y_tmp = np.array([0, 1] * 20)
        LGBMClassifier(boosting_type="goss", n_estimators=2, verbosity=-1).fit(X_tmp, y_tmp)
        _GOSS_OK = True
    except Exception:
        _GOSS_OK = False
    return _GOSS_OK


def suggest_params(name: str, trial: optuna.Trial) -> tuple[dict, dict]:
    """Sample one conditional configuration from Optuna.

    Returns:
        params   : dict ready for pipeline_for(name, params) (exact sklearn/TabNet keys)
        log_meta : extra readable labels (e.g., penalty name for option_comparison.csv)
    """
    log_meta = {}

    if name == "Logistic Regression":
        C = trial.suggest_float("C", 1e-4, 1e6, log=True)
        pair = trial.suggest_categorical("solver_penalty", ["lbfgs_l2", "saga_l1", "saga_l2", "saga_elasticnet"])
        solver, penalty = pair.split("_", 1)
        cw = trial.suggest_categorical("class_weight", [None, "balanced"])
        params = {"C": C, "solver": solver, "class_weight": cw, "max_iter": 2000}
        log_meta.update({"solver": solver, "penalty": penalty})

        if penalty == "elasticnet":
            l1_ratio = trial.suggest_float("l1_ratio", 0.1, 0.9)
            params["l1_ratio"] = l1_ratio
            if _SKLEARN_VER < (1, 8):
                params["penalty"] = "elasticnet"
        elif _SKLEARN_VER >= (1, 8):
            # sklearn >= 1.8 uses l1_ratio instead of the deprecated penalty argument.
            params["l1_ratio"] = 1.0 if penalty == "l1" else 0.0
        else:
            params["penalty"] = penalty
        return params, log_meta

    if name == "LDA":
        solver = trial.suggest_categorical("solver", ["svd", "lsqr", "eigen"])
        params = {"solver": solver}
        if solver in ("lsqr", "eigen"):
            mode = trial.suggest_categorical("shrinkage_mode", ["auto", "manual"])
            if mode == "auto":
                params["shrinkage"] = "auto"
            else:
                # Start at 0.01 so eigen never hits a singular covariance matrix
                params["shrinkage"] = trial.suggest_float("shrinkage", 0.01, 1.0)
        return params, log_meta

    if name == "k-NN":
        return {
            "n_neighbors": trial.suggest_int("n_neighbors", 1, 50),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
            "metric": trial.suggest_categorical("metric", ["euclidean", "manhattan"]),
        }, log_meta

    if name == "SVM":
        kernel = trial.suggest_categorical("kernel", ["rbf", "linear", "poly"])
        params = {
            "kernel": kernel,
            "C": trial.suggest_float("C", 1e-2, 1e4, log=True),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        }
        if kernel in ("rbf", "poly"):
            params["gamma"] = trial.suggest_float("gamma", 1e-4, 1.0, log=True)
        if kernel == "poly":
            params["degree"] = trial.suggest_int("degree", 2, 3)
        return params, log_meta

    if name == "Random Forest":
        return {
            "max_depth": trial.suggest_categorical("max_depth", [None, 10, 15, 20, 30, 40, 60, 80]),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5]),
            "criterion": trial.suggest_categorical("criterion", ["gini", "entropy"]),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced", "balanced_subsample"]),
            "max_samples":trial.suggest_categorical("max_samples", [0.2, 0.5, 0.7, 1.0])
        }, log_meta

    if name == "LightGBM":
        boost_opts = ["gbdt", "goss"] if _lgbm_supports_goss() else ["gbdt"]
        btype = trial.suggest_categorical("boosting_type", boost_opts)
        params = {
            "boosting_type": btype,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 511),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
            "extra_trees":trial.suggest_categorical("extra_trees", [True, False])
        }
        if btype == "goss":
            # GOSS performs its own gradient-based sampling and cannot be combined with bagging.
            params["subsample"] = 1.0
            params["subsample_freq"] = 0
        else:
            sub = trial.suggest_float("subsample", 0.5, 1.0)
            params["subsample"] = sub
            params["subsample_freq"] = 1 if sub < 1.0 else 0
        return params, log_meta

    if name == "MLP":
        solver = trial.suggest_categorical("solver", ["adam", "sgd"])
        arch_map = {
            "64": (64,), "128": (128,), "256": (256,), "512": (512,), "1024": (1024,),
            "128_64": (128, 64), "256_128": (256, 128), "128_64_32": (128, 64, 32), "512_256": (512, 256)
        }
        arch_key = trial.suggest_categorical("hidden_layer_sizes", list(arch_map))
        params = {
            "solver": solver,
            "hidden_layer_sizes": arch_map[arch_key],
            "activation": trial.suggest_categorical("activation", ["relu", "tanh"]),
            "alpha": trial.suggest_float("alpha", 1e-6, 1e-1, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256, 512]),
            "early_stopping": False,  # controlled explicitly by our fixed-patience loop
            "random_state": RANDOM_SEED,
        }
        if solver == "adam":
            params["learning_rate_init"] = trial.suggest_float("lr_adam", 1e-4, 1e-2, log=True)
        else:
            params["learning_rate_init"] = trial.suggest_float("lr_sgd", 1e-3, 1e-1, log=True)
            params["momentum"] = trial.suggest_float("momentum", 0.0, 0.95)
            params["nesterovs_momentum"] = True
        return params, log_meta

    if name == "TabNet":
        opt = trial.suggest_categorical("optimizer", ["Adam", "AdamW", "SGD"])
        params = {
            "optimizer": opt,
            "n_d": trial.suggest_categorical("n_d", [16, 32, 64, 128, 256]),
            "n_steps": trial.suggest_int("n_steps", 2, 6),
            "gamma": trial.suggest_float("gamma", 1.0, 2.0),
            "lambda_sparse": trial.suggest_float("lambda_sparse", 1e-6, 1e-2, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [1024, 2048, 4096]),
            "mask_type": trial.suggest_categorical("mask_type", ["sparsemax", "entmax"]),
            "max_epochs": 150,
            "patience": 20,
        }
        if opt == "Adam":
            params["lr"] = trial.suggest_float("lr_adam", 1e-3, 5e-2, log=True)
        elif opt == "AdamW":
            params["lr"] = trial.suggest_float("lr_adamw", 1e-3, 5e-2, log=True)
            params["weight_decay"] = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
        else:
            params["lr"] = trial.suggest_float("lr_sgd", 5e-3, 2e-1, log=True)
            params["momentum"] = trial.suggest_float("momentum", 0.0, 0.95)
        return params, log_meta

    raise ValueError(f"Unknown model: {name}")


def warn_if_at_edge(name: str, params: dict) -> None:
    """Print a warning whenever a winning numeric parameter sits at the edge of its search range."""
    bounds = dict(NUMERIC_BOUNDS.get(name, {}))
    # Add conditional learning-rate bounds for MLP and TabNet.
    if name == "MLP":
        bounds["learning_rate_init"] = (1e-3, 1e-1) if params.get("solver") == "sgd" else (1e-4, 1e-2)
    elif name == "TabNet":
        bounds["lr"] = (5e-3, 2e-1) if params.get("optimizer") == "SGD" else (1e-3, 5e-2)

    for k, (lo, hi) in bounds.items():
        if k not in params or not isinstance(params[k], (int, float, np.number)):
            continue
        val = float(params[k])
        if lo > 0 and hi / lo >= 100:
            pos = (np.log10(max(val, 1e-15)) - np.log10(lo)) / (np.log10(hi) - np.log10(lo))
        else:
            pos = (val - lo) / max(hi - lo, 1e-12)
        if pos <= 0.03:
            print(f"   [edge-warn] {name}.{k}={val:g} is at the LOWER edge ({lo:g}) of its search range.")
        elif pos >= 0.97:
            print(f"   [edge-warn] {name}.{k}={val:g} is at the UPPER edge ({hi:g}) of its search range.")


# --------------------------------------------------------------------------- #
# Fold evaluation with fixed-patience early stopping (iterative models)
# --------------------------------------------------------------------------- #
def _prep_folds(name: str, X: pd.DataFrame, y: pd.Series, splits: list):
    """Fit the exact b_experiments.py preprocessor (sentinel + scaler) inside each fold."""
    base_pipe = pipeline_for(name)
    pre_template = base_pipe[:-1]  # sentinel_step + StandardScaler, zero leakage across folds
    prepared = []
    y_arr = np.asarray(y)
    for tr_idx, va_idx in splits:
        pre = clone(pre_template)
        X_tr = pre.fit_transform(X.iloc[tr_idx], y_arr[tr_idx])
        X_va = pre.transform(X.iloc[va_idx])
        prepared.append((X_tr, y_arr[tr_idx], X_va, y_arr[va_idx], tr_idx, va_idx))
    return prepared


def _eval_no_iter(name: str, params: dict | None, X: pd.DataFrame, y: pd.Series, splits: list):
    """Standard CV evaluation for models without an iteration axis (LR, NB, k-NN, SVM)."""
    fold_rows = []
    y_arr = np.asarray(y)
    for tr_idx, va_idx in splits:
        pipe = pipeline_for(name, params)
        pipe.fit(X.iloc[tr_idx], y_arr[tr_idx])
        if hasattr(pipe, "predict_proba"):
            score = pipe.predict_proba(X.iloc[va_idx])[:, 1]
            is_proba = True
        else:
            score = pipe.decision_function(X.iloc[va_idx])
            is_proba = False
        fold_rows.append(_fold_metrics(y_arr[va_idx], score, is_proba))
    return _aggregate_folds(fold_rows), None, {}


def _eval_lightgbm(params: dict | None, X: pd.DataFrame, y: pd.Series, splits: list, trial=None):
    """Fixed-patience LightGBM CV using lgb.cv with explicit folds and return_cvbooster=True.

    Note: under SENTINEL_CHOICE='keep', StandardScaler is strictly monotonic so tree splits
    on raw X match the pipeline identically. Evaluates every 10 rounds, 3-step moving-average
    log-loss, warm-up=100, patience=50, max=2000 rounds. Reports -smoothed_logloss to Optuna.
    """
    import lightgbm as lgb

    p = dict(params or {})
    lgb_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": p.get("boosting_type", "gbdt"),
        "learning_rate": p.get("learning_rate", 0.1),
        "num_leaves": int(p.get("num_leaves", 31)),
        "min_child_samples": int(p.get("min_child_samples", 20)),
        "colsample_bytree": float(p.get("colsample_bytree", 1.0)),
        "reg_alpha": float(p.get("reg_alpha", 0.0)),
        "reg_lambda": float(p.get("reg_lambda", 0.0)),
        "is_unbalance": (p.get("class_weight") == "balanced"),
        "extra_trees": bool(p.get("extra_trees", False)),
        "seed": RANDOM_SEED,
        "verbosity": -1,
        "n_jobs": CPU_JOBS,
    }
    if lgb_params["boosting_type"] != "goss":
        lgb_params["subsample"] = float(p.get("subsample", 1.0))
        lgb_params["subsample_freq"] = int(p.get("subsample_freq", 0))

    # Every 10 rounds = 1 step -> warm-up 100 rounds (10 steps), patience 50 rounds (5 steps).
    tracker = EarlyStopTracker(min_steps=10, patience=5, tol=EARLY_STOP_TOL, ma_window=3)

    def _fixed_patience_cb(env):
        round_num = env.iteration + 1
        if round_num % 10 != 0:
            return
        step = round_num // 10
        val_ll = float(env.evaluation_result_list[0][2])
        ma_ll, _, should_stop = tracker.update(step, val_ll)
        if trial is not None:
            # Study maximizes PR-AUC, so report negative log-loss (higher = better).
            trial.report(-ma_ll, step=round_num)
            if trial.should_prune():
                raise optuna.TrialPruned()
        if should_stop:
            raise lgb.EarlyStopException(tracker.best_step * 10, env.evaluation_result_list)

    _fixed_patience_cb.order = 30
    dtrain = lgb.Dataset(X, label=np.asarray(y))
    cv_res = lgb.cv(
        lgb_params,
        dtrain,
        num_boost_round=2000,
        folds=splits,
        stratified=False,
        callbacks=[_fixed_patience_cb],
        return_cvbooster=True,
    )
    best_round = max(10, tracker.best_step * 10)
    boosters = cv_res["cvbooster"].boosters

    fold_rows = []
    y_arr = np.asarray(y)
    for booster, (_, va_idx) in zip(boosters, splits):
        proba = booster.predict(X.iloc[va_idx], num_iteration=best_round)
        fold_rows.append(_fold_metrics(y_arr[va_idx], proba, is_proba=True))

    return _aggregate_folds(fold_rows), best_round, {"n_estimators": best_round}


def _eval_random_forest(params: dict | None, prepared_folds: list, trial=None):
    """Fixed-patience Random Forest CV: warm_start adds 25 trees/step, patience=4, max=500."""
    p = dict(params or {})
    p.pop("n_estimators", None)
    models = [
        RandomForestClassifier(warm_start=True, n_estimators=25, random_state=RANDOM_SEED, n_jobs=CPU_JOBS, **p)
        for _ in prepared_folds
    ]
    tracker = EarlyStopTracker(min_steps=2, patience=4, tol=EARLY_STOP_TOL, ma_window=3)
    best_probas = None

    for step, n_trees in enumerate(range(25, 501, 25), start=1):
        step_probas = []
        step_losses = []
        for clf, (X_tr, y_tr, X_va, y_va, _, _) in zip(models, prepared_folds):
            clf.set_params(n_estimators=n_trees)
            clf.fit(X_tr, y_tr)
            proba = clf.predict_proba(X_va)[:, 1]
            step_probas.append(proba)
            step_losses.append(log_loss(y_va, _clip_proba(proba)))

        ma_ll, is_best, should_stop = tracker.update(step, float(np.mean(step_losses)))
        if is_best:
            best_probas = step_probas
        if trial is not None:
            trial.report(-ma_ll, step=n_trees)
            if trial.should_prune():
                raise optuna.TrialPruned()
        if should_stop:
            break

    best_trees = tracker.best_step * 25
    fold_rows = [
        _fold_metrics(y_va, proba, is_proba=True)
        for proba, (_, _, _, y_va, _, _) in zip(best_probas, prepared_folds)
    ]
    return _aggregate_folds(fold_rows), best_trees, {"n_estimators": best_trees}


def _eval_mlp(params: dict | None, prepared_folds: list, trial=None):
    """Fixed-patience GPU MLP CV using partial_fit (1 epoch/step across all folds)."""
    import torch

    p = dict(params or {})
    solver = p.get("solver", "adam")
    p["early_stopping"] = False
    p.setdefault("random_state", RANDOM_SEED)
    p.pop("max_iter", None)

    min_ep, patience, max_ep = (30, 30, 300) if solver == "sgd" else (20, 20, 200)
    dev = torch.device(TORCH_DEVICE)

    # Pre-load each fold onto GPU once for the entire trial
    gpu_folds = [
        (
            torch.as_tensor(np.asarray(X_tr, dtype=np.float32), device=dev),
            torch.as_tensor(np.asarray(y_tr, dtype=np.float32), device=dev),
            torch.as_tensor(np.asarray(X_va, dtype=np.float32), device=dev),
            y_va,
        )
        for X_tr, y_tr, X_va, y_va, _, _ in prepared_folds
    ]

    models = [MLPSklearn(max_iter=1, **p) for _ in gpu_folds]
    tracker = EarlyStopTracker(min_steps=min_ep, patience=patience, tol=EARLY_STOP_TOL, ma_window=3)
    best_probas = None

    for epoch in range(1, max_ep + 1):
        step_probas = []
        step_losses = []
        for clf, (X_tr_t, y_tr_t, X_va_t, y_va) in zip(models, gpu_folds):
            clf.partial_fit(X_tr_t, y_tr_t)
            proba = clf.predict_proba(X_va_t)[:, 1]
            step_probas.append(proba)
            step_losses.append(log_loss(y_va, _clip_proba(proba)))

        ma_ll, is_best, should_stop = tracker.update(epoch, float(np.mean(step_losses)))
        if is_best:
            best_probas = step_probas
        if trial is not None:
            trial.report(-ma_ll, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
        if should_stop:
            break

    best_epoch = max(1, tracker.best_step)
    fold_rows = [
        _fold_metrics(y_va, proba, is_proba=True)
        for proba, (_, _, _, y_va) in zip(best_probas, gpu_folds)
    ]
    return _aggregate_folds(fold_rows), best_epoch, {"max_iter": best_epoch, "early_stopping": False}


def _eval_tabnet(params: dict | None, prepared_folds: list):
    """TabNet CV using its built-in per-fold early stopping (patience=20, max_epochs=150).

    Deviation note: pytorch-tabnet does not expose a 1-epoch partial_fit hook, so each
    fold trains with its own validation split as eval_set and we take the median best epoch.
    """
    p = dict(params or {})
    p.setdefault("max_epochs", 150)
    p.setdefault("patience", 20)
    fold_rows = []
    best_epochs = []

    for X_tr, y_tr, X_va, y_va, _, _ in prepared_folds:
        clf = TabNetSklearn(**p)
        clf.fit(X_tr, y_tr, eval_set=(X_va, y_va))
        proba = clf.predict_proba(X_va)[:, 1]
        fold_rows.append(_fold_metrics(y_va, proba, is_proba=True))
        best_epochs.append(clf.best_epoch_)

    med_epoch = int(np.median(best_epochs))
    return _aggregate_folds(fold_rows), med_epoch, {"max_epochs": med_epoch, "patience": 20}


def evaluate_config(name: str, params: dict | None, X: pd.DataFrame, y: pd.Series,
                    splits: list, prepared_folds: list | None = None, trial=None):
    """Dispatch to the right CV evaluator (fixed-patience loop or standard CV)."""
    if name == "LightGBM":
        return _eval_lightgbm(params, X, y, splits, trial=trial)
    if name == "Random Forest":
        folds = prepared_folds if prepared_folds is not None else _prep_folds(name, X, y, splits)
        return _eval_random_forest(params, folds, trial=trial)
    if name == "MLP":
        folds = prepared_folds if prepared_folds is not None else _prep_folds(name, X, y, splits)
        return _eval_mlp(params, folds, trial=trial)
    if name == "TabNet":
        folds = prepared_folds if prepared_folds is not None else _prep_folds(name, X, y, splits)
        return _eval_tabnet(params, folds)
    return _eval_no_iter(name, params, X, y, splits)


# --------------------------------------------------------------------------- #
# Outer Optuna search + 5-fold confirmation + threshold scan
# --------------------------------------------------------------------------- #
def make_search_subsample(name: str, X: pd.DataFrame, y: pd.Series, quick: bool):
    """Draw ONE fixed-seed stratified subsample per model for the outer Optuna search."""
    rows = ROWS_SEARCH[name]
    if quick:
        rows = (len(X) // 2) if rows is None else max(2000, rows // 2)
    if rows is not None and rows < len(X):
        X_sub, _, y_sub, _ = train_test_split(X, y, train_size=rows, stratify=y, random_state=RANDOM_SEED)
        return X_sub.reset_index(drop=True), y_sub.reset_index(drop=True)
    return X.reset_index(drop=True), y.reset_index(drop=True)


def run_optuna_search(name: str, X_train: pd.DataFrame, y_train: pd.Series, quick: bool):
    """Run the 3-fold subsampled Optuna search with MedianPruner and stagnation stop."""
    X_sub, y_sub = make_search_subsample(name, X_train, y_train, quick)
    cv3 = StratifiedKFold(n_splits=SEARCH_FOLDS, shuffle=True, random_state=RANDOM_SEED)
    splits = list(cv3.split(X_sub, y_sub))

    # Pre-fit sentinel + StandardScaler once per fold for iterative models (identical across trials).
    prepared = _prep_folds(name, X_sub, y_sub, splits) if name in {"Random Forest", "MLP", "TabNet"} else None

    n_trials = TRIAL_BUDGET[name]
    timeout = TIMEOUT_SEC[name]
    if quick:
        n_trials = 8 if name in {"SVM", "TabNet"} else min(12, n_trials)
        timeout = 480  # 8 minutes per model in --quick mode

    print(f"   search: rows={len(X_sub):,} | 3-fold CV | max_trials={n_trials} | timeout={timeout}s")
    sampler = optuna.samplers.TPESampler(seed=RANDOM_SEED, n_startup_trials=N_STARTUP_TRIALS)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=N_STARTUP_TRIALS, n_warmup_steps=0)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner)

    trial_records = []

    def objective(trial: optuna.Trial) -> float:
        t0 = time.time()
        params, log_meta = suggest_params(name, trial)
        try:
            metrics, stopped_step, extra = evaluate_config(
                name, params, X_sub, y_sub, splits, prepared_folds=prepared, trial=trial
            )
            final_params = {**params, **extra}
            trial.set_user_attr("final_params", _to_native(final_params))
            rec = {
                "trial": trial.number,
                "pruned": False,
                "stopped_step": stopped_step,
                "time_sec": round(time.time() - t0, 2),
                **metrics,
                **{f"param_{k}": v for k, v in _to_native(final_params).items()},
                **{f"opt_{k}": v for k, v in log_meta.items()},
            }
            trial_records.append(rec)
            return metrics["PR_AUC"]
        except optuna.TrialPruned:
            trial_records.append({
                "trial": trial.number,
                "pruned": True,
                "stopped_step": None,
                "time_sec": round(time.time() - t0, 2),
                "PR_AUC": float("nan"),
                **{f"param_{k}": v for k, v in _to_native(params).items()},
                **{f"opt_{k}": v for k, v in log_meta.items()},
            })
            raise

    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        callbacks=[StagnationCallback(N_STARTUP_TRIALS, STAGNATION_PATIENCE)],
    )

    trials_df = pd.DataFrame(trial_records)

    # Collect top 3 distinct completed configurations by PR-AUC for 5-fold confirmation.
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    completed.sort(key=lambda t: t.value, reverse=True)
    top3 = []
    seen = set()
    for t in completed:
        p = t.user_attrs.get("final_params", {})
        key = json.dumps(p, sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            top3.append(params_from_text(json.dumps(p)))
        if len(top3) == 3:
            break

    return top3, trials_df, len(X_sub)


def confirm_on_full_train(name: str, top3: list[dict], X_train: pd.DataFrame, y_train: pd.Series):
    """Re-evaluate library default + top 3 candidates on 100% of X_train with 5-fold CV."""
    splits = list(make_cv().split(X_train, y_train))
    prepared = _prep_folds(name, X_train, y_train, splits) if name in {"Random Forest", "MLP", "TabNet"} else None

    print("   confirming library default on full X_train (5-fold CV) ...")
    t0 = time.time()
    default_metrics, def_step, _ = evaluate_config(name, None, X_train, y_train, splits, prepared_folds=prepared)
    default_sec = time.time() - t0
    print(f"     default | PR-AUC={default_metrics['PR_AUC']:.4f} | F1={default_metrics['F1']:.4f} | step={def_step}")

    best_params, best_metrics, best_sec = {}, default_metrics, default_sec
    for idx, cand in enumerate(top3, start=1):
        t0 = time.time()
        m, step, extra = evaluate_config(name, cand, X_train, y_train, splits, prepared_folds=prepared)
        sec = time.time() - t0
        merged = {**cand, **extra}
        print(f"     cand {idx}/{len(top3)} | PR-AUC={m['PR_AUC']:.4f} (±{m['PR_AUC_std']:.4f}) | "
              f"F1={m['F1']:.4f} | FPR={m['FPR']:.4f} | step={step}")
        if m["PR_AUC"] > best_metrics["PR_AUC"]:
            best_params, best_metrics, best_sec = merged, m, sec

    if not best_params:
        print("     [guard] No candidate beat library default on full 5-fold CV -> keeping default.")

    return default_metrics, default_sec, best_params, best_metrics, best_sec


def scan_threshold(pipeline, X: pd.DataFrame, y: pd.Series):
    """Tune decision threshold on 5-fold OOF probabilities (kept separate and last)."""
    if not hasattr(pipeline, "predict_proba"):
        print("   no probabilities (SVM): threshold stays at default (0.0 on decision_function)")
        return None
    proba = cross_val_predict(pipeline, X, y, cv=make_cv(), method="predict_proba")[:, 1]
    table = pd.DataFrame([{"threshold": t, **all_metrics(y, proba, t)} for t in THRESHOLDS]).set_index("threshold")
    best = float(table["F1"].idxmax())
    print(f"   best OOF F1={table.loc[best, 'F1']:.4f} at threshold={best:g} (default 0.5)")
    return best


# --------------------------------------------------------------------------- #
# Tune one model end-to-end
# --------------------------------------------------------------------------- #
def tune_one(name: str, X_train: pd.DataFrame, y_train: pd.Series, quick: bool) -> None:

    print(f"\n{'=' * 72}\n{name}  (Optuna TPE + MedianPruner | {'QUICK' if quick else 'FULL'})\n{'=' * 72}")
    top3, trials_df, rows_used = run_optuna_search(name, X_train, y_train, quick)

    if not top3:
        print(f"   [warn] {name} produced no completed trials -- skipping confirmation.")
        return

    default_m, default_sec, best_params, tuned_m, tuned_sec = confirm_on_full_train(
        name, top3, X_train, y_train
    )
    warn_if_at_edge(name, best_params)

    print("   threshold scan (5-fold OOF on full X_train) ...")
    threshold = scan_threshold(pipeline_for(name, best_params), X_train, y_train)

    # Save in the existing tuning_results.csv schema (without Val_* since X_val is never used).
    row = {
        "Model": name,
        "Method": "optuna_v2",
        "Trials": len(trials_df),
        "Rows_searched": rows_used,
        "Best_params": json.dumps(_to_native(best_params)),
        "Threshold": threshold,
        "Default_F1": default_m["F1"],
        "Default_FPR": default_m["FPR"],
        "Default_MCC": default_m["MCC"],
        "Default_ROC_AUC": default_m["ROC_AUC"],
        "Default_PR_AUC": default_m["PR_AUC"],
        "Default_F1_std": default_m["F1_std"],
        "Default_Time_Sec": round(default_sec / CONFIRM_FOLDS, 2),
        "Tuned_F1": tuned_m["F1"],
        "Tuned_FPR": tuned_m["FPR"],
        "Tuned_MCC": tuned_m["MCC"],
        "Tuned_ROC_AUC": tuned_m["ROC_AUC"],
        "Tuned_PR_AUC": tuned_m["PR_AUC"],
        "Tuned_PR_AUC_std": tuned_m["PR_AUC_std"],
        "Tuned_LogLoss": tuned_m["LogLoss"],
        "Tuned_F1_std": tuned_m["F1_std"],
        "Tuned_Time_Sec": round(tuned_sec / CONFIRM_FOLDS, 2),
    }
    save_row(RESULTS_FILE, row)

    print(f"   saved winner -> {RESULTS_FILE}")


def plot_tuned_bias_variance(names: list[str], X_train: pd.DataFrame, y_train: pd.Series, quick: bool = False):
    """Plot 3-fold CV Binary Cross-Entropy (Log-Loss) vs. complexity:
    Blue = Untuned (library default), Red = Tuned (Optuna winner);
    Solid = Train, Dashed/Dotted = Validation."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.model_selection import validation_curve

    if not RESULTS_FILE.exists():
        print(f"{RESULTS_FILE} not found. Tune at least one model first.")
        return

    res_df = pd.read_csv(RESULTS_FILE).set_index("Model")
    # (param, values, log_x, invert_x) — left -> right is always low -> high complexity
    specs = {
        "Logistic Regression": ("C", [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6], True, False),
        "LDA":                 ("shrinkage", [0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0], False, True),
        "k-NN":                ("n_neighbors", [3, 5, 9, 15, 25, 35, 50, 75, 100, 150, 200], False, True),
        "SVM":                 ("C", [1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4], True, False),
        "Random Forest":       ("max_depth", [3, 5, 10, 15, 20, 30, 40, 60, 80], False, False),
        "LightGBM":            ("num_leaves", [15, 31, 63, 127, 255, 383, 511], False, False),
        "MLP":                 ("hidden_layer_sizes", [(32,), (64,), (128,), (256,), (512,), (1024,)], False, False),
        "TabNet":              ("max_epochs", [10, 20, 40, 75, 110, 150, 220], False, False),
    }

    run_list = [n for n in names if n in specs and n in res_df.index]
    if not run_list:
        print("No matching tuned models in tuning_results.csv to plot.")
        return

    ncols = min(4, len(run_list))
    nrows = (len(run_list) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 4.0 * nrows), squeeze=False)
    axes = axes.ravel()

    for ax, name in zip(axes, run_list):
        param, values, log_x, invert_x = specs[name]
        print(f"[bias-variance] {name}: sweeping {param} (untuned vs tuned) ...")
        X_sub, y_sub = make_search_subsample(name, X_train, y_train, quick=quick)
        cv3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
        x_plot = [v[0] if isinstance(v, tuple) else v for v in values]

        # Build untuned (default) and tuned parameter dicts, removing the swept param
        untuned_p = {}
        tuned_p = params_from_text(res_df.loc[name, "Best_params"])
        tuned_p.pop(param, None)

        for cfg in (untuned_p, tuned_p):
            if name == "LDA":
                cfg["solver"] = "lsqr"          # required to sweep shrinkage
            if name == "SVM":
                cfg["probability"] = True       # required for neg_log_loss
            if name == "MLP":
                cfg["early_stopping"] = False
            if name == "TabNet":
                cfg["patience"] = 0

        # Run both sweeps ONCE: Blue = Untuned (thicker underlay), Red = Tuned (thinner overlay)
        untuned_va_mean, tuned_va_mean = None, None
        styles = [
            ("untuned", untuned_p, "#4c78a8", dict(tr_lw=3.0, va_lw=3.4, ms=6.0, marker="o", alpha=0.55, va_ls="--")),
            ("tuned",   tuned_p,   "#e45756", dict(tr_lw=1.4, va_lw=1.8, ms=3.8, marker="D", alpha=0.95, va_ls=":")),
        ]
        for tag, cfg, color, st in styles:
            pipe = pipeline_for(name, cfg)
            tr_scores, va_scores = validation_curve(
                pipe, X_sub, y_sub,
                param_name=param_name(pipe, param),
                param_range=values,
                cv=cv3, scoring="neg_log_loss", n_jobs=1,
            )
            tr_loss, va_loss = -tr_scores, -va_scores
            tr_m = tr_loss.mean(axis=1)
            va_m, va_s = va_loss.mean(axis=1), va_loss.std(axis=1)

            ax.plot(x_plot, tr_m, linestyle="-", marker=st["marker"], color=color,
                    lw=st["tr_lw"], ms=st["ms"], alpha=st["alpha"], label=f"{tag} train")
            ax.plot(x_plot, va_m, linestyle=st["va_ls"], marker=st["marker"], color=color,
                    lw=st["va_lw"], ms=st["ms"], alpha=st["alpha"], label=f"{tag} val")
            ax.fill_between(x_plot, va_m - va_s, va_m + va_s, color=color, alpha=0.10)

            if tag == "untuned":
                untuned_va_mean = va_m
            else:
                tuned_va_mean = va_m

        # Flag intentionally overlapping curves so they never look like missing data
        if np.allclose(untuned_va_mean, tuned_va_mean, atol=1e-3):
            ax.text(
                0.97, 0.95, "untuned ≈ tuned\n(lines overlap)",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.85),
            )

        # Mark the optimal complexity point on the tuned validation curve
        best_i = int(np.argmin(tuned_va_mean))
        best_x, best_y = x_plot[best_i], float(tuned_va_mean[best_i])
        ax.axvline(best_x, color="#2ca02c", ls="--", lw=1.2, alpha=0.85, label="tuned opt")
        ax.scatter([best_x], [best_y], color="#2ca02c", s=60, zorder=5, edgecolor="white", linewidth=0.9)

        if log_x:
            ax.set_xscale("log")
        if invert_x:
            ax.invert_xaxis()
        ax.set_title(f"{name}\ntuned opt: {param}={best_x:g} (BCE={best_y:.4f})", fontsize=9)
        ax.set_xlabel(f"{param} (→ higher complexity)", fontsize=8)
        ax.set_ylabel("Binary Cross-Entropy (Log-Loss)", fontsize=8)
        ax.grid(alpha=0.25)

    for ax in axes[len(run_list):]:
        ax.axis("off")
    axes[0].legend(fontsize=7.5, loc="best")
    fig.suptitle("Part B — Untuned vs. Tuned Bias-Variance Curves (3-Fold CV BCE, 30 Features)", fontsize=11)
    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "bias_variance_curves.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved -> {out_path.resolve()}")

# --------------------------------------------------------------------------- #
# CLI entry point
# --------------------------------------------------------------------------- #
def main(args: list[str]) -> None:
    X_train, y_train, _, _ = get_data()
    quick = "--quick" in args
    names = pick_models(args)

    if "--curves" in args:
        plot_tuned_bias_variance(names, X_train, y_train, quick=quick)
        return

    done = set(pd.read_csv(RESULTS_FILE)["Model"]) if RESULTS_FILE.exists() else set()
    for name in names:
        if name in done:
            print(f"\n[skip] {name} already has a row in {RESULTS_FILE}")
            continue
        try:
            tune_one(name, X_train, y_train, quick=quick)
        except Exception as exc:
            print(f"\n[error] {name} failed: {type(exc).__name__}: {exc}")

    # plot_tuned_bias_variance(names, X_train, y_train, quick=quick)
    print(f"\nDone. Outputs in {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main(sys.argv[1:])