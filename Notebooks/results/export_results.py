"""
Collect the numbers the two notebooks show into small JSON files in this folder (numbers only, no images).

    python Notebooks/results/export_results.py          (from the project folder)

Reads the private Kaggle run outputs in kaggle/runs/ (on the laptop that ran the jobs) and writes:
    training_summary.json   the 5 cross-validation runs (seed 42) + the final model's run
    test_report.json        the one-time test report (a copy of rg-final-test-cpu/final_test_report.json)
"""
import glob
import json
import os
import shutil

import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUNS = os.path.join(PROJECT, "kaggle", "runs")
OUT = os.path.dirname(os.path.abspath(__file__))


def find(pattern):
    paths = glob.glob(os.path.join(RUNS, "**", pattern), recursive=True)
    if len(paths) != 1:
        raise FileNotFoundError(f"expected one {pattern} under {RUNS}, found {len(paths)}")
    return paths[0]


def fold_run(fold):
    folder = os.path.dirname(find(f"B_f{fold}_s42_384_mix/run.json"))
    run = json.load(open(os.path.join(folder, "run.json")))
    oof = np.load(os.path.join(folder, "oof_preds.npz"))
    m = run["metrics"]
    return {
        "fold": fold,
        "epochs": run["history"]["model"]["epochs"],            # phase, epoch, val_score, loss
        "best_val_score": run["history"]["model"]["best_val_score"],
        "n_val": m["n"],
        "metrics": {k: m[k] for k in ("qwk", "accuracy", "within1", "referable_sens", "referable_spec",
                                      "sight_threat_sens", "sight_threat_spec", "referable_auc", "any_dr_auc")},
        "y_true": oof["y_true"].astype(int).tolist(),            # true grade of each left-out image
        "pred": oof["pred"].astype(int).tolist(),                # predicted grade
        "extra_data": run["extra_data"],
    }


full = json.load(open(find("B_full_s42_384_mix/full_run.json")))
summary = {
    "model": "B384-mix-v2",
    "folds": [fold_run(f) for f in range(5)],
    "full_model": {
        "epochs": full["history"]["model"]["epochs"],
        "ft_stop_epoch": full["config"]["ft_stop_epoch"],
        "n_train": full["data"]["n_train"],
        "extra_data": full["extra_data"],
        "eyepacs_dev": {k: full["eyepacs_dev_metrics"][k] for k in ("n", "qwk", "accuracy", "referable_sens",
                                                                     "referable_spec", "referable_auc")},
        "duration_s": full["duration_s"],
    },
}
with open(os.path.join(OUT, "training_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=1)
shutil.copy(os.path.join(RUNS, "rg-final-test-cpu", "final_test_report.json"), os.path.join(OUT, "test_report.json"))
print("written: training_summary.json, test_report.json")
