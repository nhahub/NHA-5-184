"""
Scoring the ONE-TIME test (run once, on 2026-11-21) with the settings frozen before it (local, CPU).

    python DR_Classification/evaluation/final_test.py --preds kaggle/runs/rg-final-test-cpu/final_test_preds.npz

What it does, for each test set (APTOS 733, IDRiD 516, EyePACS 3,428 images of 1,714 patients):
    1. take the stored test predictions of the final model (and of the 5 fold models, averaged = "ensemble")
    2. apply the frozen rules from docs/frozen_config.json:
         grade = the most probable grade
         referable if P(grade >= 2) >= 0.3269, sight-threatening if P(grade >= 3) >= 0.0277
    3. compute QWK, accuracy, AUCs, sensitivity and specificity, each with a 95% confidence interval
       (2,000 bootstrap resamples; for EyePACS whole patients are resampled, both eyes together)
    4. APTOS only: compare with v1 on the same 733 images (v1's stored predictions)
Nothing is tuned on the test data: every setting was written down before the test predictions existed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from evaluation import metrics as M  # noqa: E402

KEYS = ["qwk", "acc", "within1", "auc1", "auc2", "auc3", "ref_sens", "ref_spec", "st_sens", "st_spec"]
LABEL = {"qwk": "QWK", "acc": "accuracy", "within1": "within 1 grade", "auc1": "AUC any DR (≥1)",
         "auc2": "AUC referable (≥2)", "auc3": "AUC sight-threat. (≥3)", "ref_sens": "referable sensitivity",
         "ref_spec": "referable specificity", "st_sens": "sight-threat. sensitivity", "st_spec": "sight-threat. specificity"}


def metrics(y, P, thr):
    """All test numbers for true grades y and probabilities P (one row of 5 per image)."""
    pred = P.argmax(1)
    out = {"qwk": M.qwk(y, pred),
           "acc": float((pred == y).mean()),
           "within1": float((np.abs(pred - y) <= 1).mean())}

    # AUC for "grade >= k": how well P(grade >= k) separates the two groups (k = 1, 2, 3)
    for k in (1, 2, 3):
        positive = y >= k
        has_both_groups = 0 < positive.sum() < len(positive)
        out[f"auc{k}"] = M.binary_auc(positive.astype(int), P[:, k:].sum(1)) if has_both_groups else np.nan

    # sensitivity and specificity of the two flags, with the frozen thresholds
    flags = (("ref", 2, thr["referable"]), ("st", 3, thr["sight_threatening"]))
    for key, k, threshold in flags:
        truly_positive = y >= k
        flagged = P[:, k:].sum(1) >= threshold
        out[f"{key}_sens"] = float(flagged[truly_positive].mean()) if truly_positive.any() else np.nan
        out[f"{key}_spec"] = float((~flagged[~truly_positive]).mean()) if (~truly_positive).any() else np.nan
    return out


def boot(y, P, thr, groups=None, n_boot=2000, seed=0, P_ref=None):
    """95% confidence interval of every metric by bootstrap (or of the difference to P_ref, if given).

    Each resample draws images (or whole patients, if groups are given) with replacement.
    """
    rng = np.random.default_rng(seed)
    if groups is None:
        units = [np.array([i]) for i in range(len(y))]                  # one image per unit
    else:
        _, group_of_row = np.unique(groups, return_inverse=True)
        units = [np.where(group_of_row == g)[0] for g in range(group_of_row.max() + 1)]   # rows of one patient

    values = []
    for _ in range(n_boot):
        rows = np.concatenate([units[i] for i in rng.integers(0, len(units), len(units))])
        a = metrics(y[rows], P[rows], thr)
        b = metrics(y[rows], P_ref[rows], thr) if P_ref is not None else {k: 0.0 for k in KEYS}
        values.append([a[k] - b[k] for k in KEYS])
    values = np.array(values)
    return {k: (float(np.nanpercentile(values[:, j], 2.5)), float(np.nanpercentile(values[:, j], 97.5)))
            for j, k in enumerate(KEYS)}


def table(rows, cis):
    """Markdown table: one column per row name, value [CI] in each cell."""
    names = list(rows)
    lines = ["| metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for k in KEYS:
        cells = []
        for name in names:
            value, ci = rows[name][k], cis.get(name, {}).get(k)
            if value is None or (isinstance(value, float) and np.isnan(value)):
                cells.append("—")
            else:
                cells.append(f"{value:.3f}" + (f" [{ci[0]:.3f}–{ci[1]:.3f}]" if ci else ""))
        lines.append(f"| {LABEL[k]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def v1_probs(runs):
    """v1's stored predictions on the 733 APTOS test images: 5-class probabilities and its own grades, by id."""
    z = np.load(os.path.join(runs, "rg-v1-repro", "val_probs_v1.npz"))
    xmap = pd.read_csv(os.path.join(runs, "rg-recon", "xval_map.csv")).sort_values("row")
    P = M.cascade_probs5(z["p1"], z["p2"])
    pred = M.cascade_predict(z["p1"], z["p2"], float(z["threshold"]))
    return dict(zip(xmap.id_code, P)), dict(zip(xmap.id_code, pred))


def v1_rows(z, y, P_primary, thr, runs, n_boot):
    """APTOS only: the v1 row and the "primary - v1" difference row (paired on the same images)."""
    v1_p, v1_pred = v1_probs(runs)
    ids = z["aptos|id"]
    P_v1 = np.stack([v1_p[i] for i in ids])
    pred_v1 = np.array([v1_pred[i] for i in ids])
    m = metrics(y, P_v1, thr)
    m["qwk"] = M.qwk(y, pred_v1)                  # v1's grades come from its own decision rule
    m["acc"] = float((pred_v1 == y).mean())
    diff_ci = boot(y, P_primary, thr, None, n_boot, P_ref=P_v1)
    return m, diff_ci


def confusion_lines(y, P):
    """The confusion matrix of the primary model as markdown lines."""
    C = M.confusion(y, P.argmax(1), 5)
    lines = ["\nPrimary model confusion matrix (rows = true, cols = predicted):\n",
             "| true \\ pred | 0 | 1 | 2 | 3 | 4 | recall |\n|---|---|---|---|---|---|---|"]
    for g in range(5):
        recall = C[g, g] / C[g].sum() if C[g].sum() else float("nan")
        lines.append(f"| {g} | " + " | ".join(str(int(v)) for v in C[g]) + f" | {recall:.2f} |")
    return C, lines


def quality_lines(z, y, P, thr):
    """EyePACS only: results split by EyeQ photo quality (groups of at least 30 images)."""
    q = z["eyepacs|quality"]
    lines = ["EyePACS by EyeQ quality (primary model):\n",
             "| quality | n | QWK | AUC ≥2 | AUC ≥3 | ref. sens/spec |\n|---|---|---|---|---|---|"]
    for value, name in ((0, "Good"), (1, "Usable"), (2, "Reject"), (-1, "no label")):
        chosen = q == value
        if chosen.sum() >= 30:
            r = metrics(y[chosen], P[chosen], thr)
            lines.append(f"| {name} | {int(chosen.sum())} | {r['qwk']:.3f} | {r['auc2']:.3f} | {r['auc3']:.3f} | "
                         f"{r['ref_sens']:.3f}/{r['ref_spec']:.3f} |")
    return lines


def score_dataset(ds, z, cfg, thr, runs, n_boot):
    """All tables for one test set; prints them and returns them for the JSON report."""
    y = z[f"{ds}|y"]
    groups = z.get(f"{ds}|patient")                         # EyePACS: patient of each image
    P_primary = z[f"{ds}|{cfg['primary']}"]
    P_ensemble = np.mean([z[f"{ds}|{r}"] for r in cfg["ensemble"]], 0)

    rows, cis = {}, {}
    rows["primary model"], cis["primary model"] = metrics(y, P_primary, thr), boot(y, P_primary, thr, groups, n_boot)
    rows["ensemble"], cis["ensemble"] = metrics(y, P_ensemble, thr), boot(y, P_ensemble, thr, groups, n_boot)
    if ds == "aptos":
        v1_metrics, diff_ci = v1_rows(z, y, P_primary, thr, runs, n_boot)
        rows["v1 cascade (thr 0.3)"] = v1_metrics
        rows["Δ primary − v1 [CI]"] = {k: rows["primary model"][k] - v1_metrics[k] for k in KEYS}
        cis["Δ primary − v1 [CI]"] = diff_ci

    patients = f", {len(np.unique(groups))} patients" if groups is not None else ""
    print(f"### {ds.upper()} test (n={len(y)}{patients}; grades {np.bincount(y, minlength=5).tolist()})\n")
    print(table(rows, cis))
    C, lines = confusion_lines(y, P_primary)
    print("\n".join(lines))
    print()
    if ds == "eyepacs" and f"{ds}|quality" in z:
        print("\n".join(quality_lines(z, y, P_primary, thr)))
        print()
    return {"n": int(len(y)), "grades": np.bincount(y, minlength=5).tolist(), "rows": rows, "ci": cis,
            "confusion_primary": C.tolist()}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="kaggle/runs")
    parser.add_argument("--preds", default="kaggle/runs/rg-final-test/final_test_preds.npz")
    parser.add_argument("--frozen", default="docs/frozen_config.json")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--json", default="kaggle/runs/rg-final-test/final_test_report.json")
    args = parser.parse_args(argv)

    cfg = json.load(open(args.frozen))
    thr = cfg["thresholds"]
    z = dict(np.load(args.preds, allow_pickle=False))
    print(f"## One-shot test evaluation — frozen config `{cfg['name']}`\n")
    print(f"Primary model: `{cfg['primary']}` · ensemble: {len(cfg['ensemble'])} models · thresholds "
          f"P(≥2) ≥ {thr['referable']:.3f}, P(≥3) ≥ {thr['sight_threatening']:.3f} · grade = argmax\n")

    report = {"frozen": cfg}
    for ds in ("aptos", "idrid", "eyepacs"):
        report[ds] = score_dataset(ds, z, cfg, thr, args.runs, args.n_boot)
    with open(args.json, "w") as f:
        json.dump(report, f, indent=1, default=float)


if __name__ == "__main__":
    main()
