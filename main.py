"""
main.py - Interactive CLI pipeline runner for PhishLite.

Runs each stage as an isolated subprocess so Part A and Part B remain strictly
decoupled and GPU/CPU memory is cleanly released between stages.

Usage:
    python main.py
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from load import CFG

ROOT = Path(__file__).resolve().parent

SCRIPTS = {
    "eda": ROOT / "eda.py",
    "baseline": ROOT / "a_baseline.py",
    "experiments": ROOT / "b_experiments.py",
    "tuning": ROOT / "b_tuning.py",
    "ensemble": ROOT / "b_ensemble.py",
    "evaluation": ROOT / "b_evaluation.py",
    "app": ROOT / "app.py",
}


def run_stage(
    label: str,
    script: Path,
    extra_args: list[str] | None = None,
    use_streamlit: bool = False,
) -> bool:
    """Execute one pipeline stage, streaming output live and recording elapsed time."""
    if not script.exists():
        print(f"\n[error] {label}: script not found -> {script}")
        return False

    if use_streamlit:
        cmd = [sys.executable, "-m", "streamlit", "run", str(script)]
    else:
        cmd = [sys.executable, str(script), *(extra_args or [])]

    print(f"\n{'=' * 72}\nSTAGE: {label}\nCMD:   {' '.join(cmd)}\n{'=' * 72}")
    t0 = time.time()
    try:
        subprocess.run(cmd, cwd=ROOT, check=True)
        print(f"[ok] {label} finished in {time.time() - t0:.1f}s")
        return True
    except subprocess.CalledProcessError as exc:
        print(f"[fail] {label} exited with code {exc.returncode} after {time.time() - t0:.1f}s")
        return False
    except KeyboardInterrupt:
        print(f"\n[interrupted] {label} stopped by user.")
        return False


def run_sequence(stages: list[tuple[str, str, list[str]]]) -> None:
    """Run one or more stages in order, halting early if a stage fails."""
    t_start = time.time()
    summary: list[tuple[str, str]] = []

    for label, key, extra in stages:
        ok = run_stage(label, SCRIPTS[key], extra_args=extra)
        summary.append((label, "OK" if ok else "FAILED"))
        if not ok:
            print(f"\nStopped because stage '{label}' did not complete.")
            break

    print(f"\n{'=' * 72}\nRUN SUMMARY (total: {time.time() - t_start:.1f}s)\n{'=' * 72}")
    for label, status in summary:
        print(f"  {status:6s} | {label}")


def print_menu(quick_mode: bool) -> None:
    mode_tag = "ON (single-seed / quick Optuna)" if quick_mode else "OFF (full budget)"
    print(f"\n{'=' * 64}")
    print("  PHISHLITE — INTERACTIVE PIPELINE CLI")
    print(f"  Seed: {CFG['reproducibility']['master_seed']} | Dataset: {CFG['paths']['dataset']}")
    print(f"  Quick Mode: {mode_tag}")
    print(f"{'=' * 64}")
    print("  [1] EDA                        (eda.py)")
    print("  [2] Part A — Baseline Models   (a_baseline.py)")
    print("  --- Part B ---")
    print("  [3] Preprocessing & Selection  (b_experiments.py)")
    print("  [4] Hyperparameter Tuning      (b_tuning.py)")
    print("  [5] Bias-Variance Curves       (b_tuning.py --curves)")
    print("  [6] Ensembling & Export        (b_ensemble.py)")
    print("  [7] Final Test Eval & SHAP     (b_evaluation.py)")
    print("  --- Workflows & App ---")
    print("  [8] Run Full Part B            (Steps 3 -> 7)")
    print("  [9] Run Entire Pipeline        (EDA -> Part A -> Part B)")
    print("  [a] Launch Streamlit App       (app.py)")
    print("  [q] Toggle Quick Mode")
    print("  [0] Exit")
    print(f"{'=' * 64}")

def interactive_cli() -> None:
    quick_mode = False

    while True:
        print_menu(quick_mode)
        try:
            choice = input("Select an option: ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting PhishLite CLI.")
            break

        if choice == "0":
            print("Goodbye.")
            break

        if choice == "q":
            quick_mode = not quick_mode
            continue

        if choice == "1":
            run_sequence([("EDA", "eda", [])])

        elif choice == "2":
            args = ["--single-seed"] if quick_mode else []
            run_sequence([("Part A — Baseline Models", "baseline", args)])

        elif choice == "3":
            step = input("  Step [sentinel/scaling/collinearity/reduction/all] (Enter = reduction): ").strip().lower()
            valid = {"", "sentinel", "scaling", "collinearity", "reduction", "all"}
            if step not in valid:
                print(f"  Invalid step '{step}'.")
                continue
            args = [step] if step else ["reduction"]
            run_sequence([(f"Part B — Experiments ({args[0]})", "experiments", args)])

        elif choice == "4":
            models = input("  Models [e.g. lgb rf svm] (Enter = all): ").strip().split()
            args = (["--quick"] if quick_mode else []) + models
            run_sequence([("Part B — Hyperparameter Tuning", "tuning", args)])

        elif choice == "5":
            args = ["--curves"] + (["--quick"] if quick_mode else [])
            run_sequence([("Part B — Bias-Variance Curves", "tuning", args)])

        elif choice == "6":
            run_sequence([("Part B — Ensemble & Artifact Export", "ensemble", [])])

        elif choice == "7":
            run_sequence([("Part B — Final Test Evaluation & SHAP", "evaluation", [])])

        elif choice == "8":
            features_path = ROOT / CFG["paths"]["features_final"]
            skip_exp = False
            if features_path.exists():
                ans = input(f"  {CFG['paths']['features_final']} already exists. Skip experiments? [Y/n]: ").strip().lower()
                skip_exp = ans in {"", "y", "yes"}

            tune_args = ["--quick"] if quick_mode else []
            stages: list[tuple[str, str, list[str]]] = []
            if not skip_exp:
                stages.append(("Part B — Feature Selection", "experiments", ["reduction"]))
            stages.extend([
                ("Part B — Hyperparameter Tuning", "tuning", tune_args),
                ("Part B — Bias-Variance Curves", "tuning", ["--curves"] + tune_args),
                ("Part B — Ensemble & Artifact Export", "ensemble", []),
                ("Part B — Final Test Evaluation & SHAP", "evaluation", []),
            ])
            run_sequence(stages)

        elif choice == "9":
            base_args = ["--single-seed"] if quick_mode else []
            tune_args = ["--quick"] if quick_mode else []
            run_sequence([
                ("EDA", "eda", []),
                ("Part A — Baseline Models", "baseline", base_args),
                ("Part B — Feature Selection", "experiments", ["reduction"]),
                ("Part B — Hyperparameter Tuning", "tuning", tune_args),
                ("Part B — Bias-Variance Curves", "tuning", ["--curves"] + tune_args),
                ("Part B — Ensemble & Artifact Export", "ensemble", []),
                ("Part B — Final Test Evaluation & SHAP", "evaluation", []),
            ])

        elif choice == "a":
            run_stage("Streamlit GUI", SCRIPTS["app"], use_streamlit=True)

        else:
            print(f"  Unknown option '{choice}'. Please pick from the menu.")


if __name__ == "__main__":
    interactive_cli()l