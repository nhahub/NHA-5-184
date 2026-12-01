"""
RetinoGrade AI - training the grading model v2 (runs on a Kaggle or Colab GPU, TensorFlow 2.21 / Keras 3).

The recipe of the final model "B384-mix-v2":
    model     EfficientNetB0 (ImageNet weights) -> average pooling -> dropout 0.3 -> 5-class softmax
    images    384 x 384, prepared by preprocess_rgb (stored as uint8 by the rg-data-v2 kernel)
    data      APTOS training folds + 8,000 EyePACS images (balanced over the grades)
    phase 1   3 epochs, backbone frozen, learning rate 1e-3          (only the new last layer learns)
    phase 2   up to 15 epochs, whole backbone, learning rate 1e-4 falling along a cosine curve
              (BatchNorm layers stay frozen)
    weights   rare grades count more: (balanced class weight) ** 0.5
    augment   random flips, rotations and small brightness / contrast changes, inside the retina only
    best epoch the epoch with the best score = 0.5 * QWK(APTOS fold) + 0.5 * QWK(EyePACS check images)

How it was run:
    5 cross-validation folds:  main({"folds": [0, 1, 2, 3, 4]})                     -> B_f0_s42_384_mix ...
    final model, all data:     main({"folds": [-1], "ft_stop_epoch": 9, "eval_eyepacs_dev": True})
                                                                                   -> B_full_s42_384_mix
    (9 = the typical best fine-tuning epoch of the 5 folds; with no fold left out there is nothing to choose on.)

Per run it writes to <out_dir>/<run_id>/: run.json (settings, scores, history), oof_preds.npz (predictions
for the left-out fold) and the .keras model file. The held-out test images are never used here.
The other experiments (two-model cascade, ordinal model, TTA, learning curve) are in archive/experiments/.
"""
from __future__ import annotations

import json
import math
import os
import platform
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # the src folder

from data import aptos_v2 as D                      # noqa: E402
from evaluation import metrics as M                 # noqa: E402

DEFAULTS = dict(
    candidate="B",              # the name of this design in docs/experiments.md (one 5-class model)
    folds=[0],                  # which folds to train, one after the other; -1 = all training data
    seed=42,
    img_size=384,               # must equal the size of the stored image arrays
    quick_test=False,           # True: 64 train / 48 check images, 1 + 1 epochs (to test the code quickly)
    batch_size=32,
    epochs_head=3, lr_head=1e-3,                        # phase 1: backbone frozen
    epochs_ft=15, lr_ft=1e-4, finetune_layers=-1,       # phase 2: -1 = the whole backbone
    patience=5,                 # stop phase 2 after 5 epochs without a better score
    dropout=0.3,
    class_weight_power=0.5,     # sample weight = (balanced class weight) ** 0.5
    augment=True,
    mixed_precision=True,       # faster on the GPU; the last layer stays float32
    extra_data="eyepacs",       # add EyePACS images to every fold's training data
    extra_n=8000,               # how many EyePACS images (balanced over the grades)
    extra_val_weight=0.5,       # share of the EyePACS QWK in the best-epoch score
    extra_val_max=800,          # EyePACS check images scored after every epoch
    eval_eyepacs_dev=False,     # after training, score the EyePACS dev patients (never used for choices)
    ft_stop_epoch=None,         # all-data model: stop phase 2 after this many epochs
    save_model=True,
    weights="imagenet",
    data_dir=None,              # None = search /kaggle/input for aptos_v2_u8.npy
    out_dir="/kaggle/working/runs",
)


# ---------------------------------------------------------------- small helpers (no TensorFlow)
def run_id(cfg: dict, fold: int) -> str:
    """Name of a run, e.g. B_f0_s42_384_mix (fold 0) or B_full_s42_384_mix (all data)."""
    part = "full" if fold < 0 else f"f{fold}"
    name = f"{cfg['candidate']}_{part}_s{cfg['seed']}_{cfg['img_size']}_mix"
    if cfg["quick_test"]:
        name += "_qt"
    return name


def balanced_sample_weights(labels, power: float, n_classes: int) -> np.ndarray:
    """A weight per image: images of rare grades count more. power 1 = fully balanced, 0 = all equal."""
    labels = np.asarray(labels).astype(int)
    counts = np.bincount(labels, minlength=n_classes)
    class_weight = (len(labels) / (n_classes * np.maximum(counts, 1))) ** power
    return class_weight[labels].astype(np.float32)


def quick_subset(idx: np.ndarray, n: int, seed: int) -> np.ndarray:
    """n random indices (for the quick test)."""
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(idx, min(n, len(idx)), replace=False))


def fraction_subset(idx: np.ndarray, labels: np.ndarray, frac: float, seed: int) -> np.ndarray:
    """The same fraction of every grade (labels are aligned with idx)."""
    if frac >= 1.0:
        return np.asarray(idx)
    rng = np.random.default_rng(seed)
    keep = []
    for grade in np.unique(labels):
        members = np.asarray(idx)[labels == grade]
        shuffled = members[rng.permutation(len(members))]
        keep.append(shuffled[:max(1, int(round(frac * len(members))))])
    return np.sort(np.concatenate(keep))


def summarize_predictions(y_true, probs5) -> dict:
    """5 probabilities per image -> predicted grade and the two screening scores."""
    probs5 = np.asarray(probs5, dtype=np.float64)
    return {
        "probs5": probs5,
        "pred": probs5.argmax(1),
        "score_dr": 1.0 - probs5[:, 0],            # P(any DR)
        "score_ref": probs5[:, 2:].sum(1),         # P(grade >= 2)
        "y_true": np.asarray(y_true).astype(np.int64),
    }


# ---------------------------------------------------------------- the model
def set_seeds(seed: int) -> None:
    """Same random numbers on every run."""
    import tensorflow as tf
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def build_model(kind: str, img_size: int, dropout: float, weights="imagenet"):
    """EfficientNetB0 backbone + new last layer. kind "softmax5" = grading, "softmax3" = quality gate.
    Returns (model, backbone)."""
    import tensorflow as tf
    from tensorflow.keras import layers

    n_outputs = {"softmax5": 5, "softmax3": 3}[kind]
    backbone = tf.keras.applications.EfficientNetB0(weights=weights, include_top=False,
                                                    input_shape=(img_size, img_size, 3))
    backbone.trainable = False
    inputs = layers.Input(shape=(img_size, img_size, 3))   # 0..255 (EfficientNet rescales inside)
    x = backbone(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(n_outputs, activation="softmax", dtype="float32")(x)
    return tf.keras.Model(inputs, outputs), backbone


def _compile(model, kind: str, lr):
    """Adam optimizer and cross-entropy loss (grades are given as numbers 0..4)."""
    import tensorflow as tf
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss="sparse_categorical_crossentropy")


def _unfreeze(backbone, n_layers: int) -> None:
    """Let the last n_layers of the backbone learn (-1 = all of them). BatchNorm layers stay frozen."""
    import tensorflow as tf
    backbone.trainable = True
    chosen = backbone.layers if n_layers < 0 else backbone.layers[-n_layers:]
    chosen_ids = set(id(layer) for layer in chosen)
    for layer in backbone.layers:
        is_batchnorm = isinstance(layer, tf.keras.layers.BatchNormalization)
        layer.trainable = id(layer) in chosen_ids and not is_batchnorm


def make_score_fn(X, val_idx, y_val, extra_val=None, extra_w: float = 0.0):
    """The score that picks the best epoch (higher = better):
    (1 - extra_w) * QWK on the APTOS fold + extra_w * QWK on the EyePACS check images."""
    def aptos_qwk(model):
        return M.qwk(y_val, D.predict_memmap(model, X, val_idx).argmax(1))

    if not extra_val:
        return aptos_qwk
    X_extra, idx_extra, y_extra = extra_val

    def mixed_score(model):
        eyepacs_qwk = M.qwk(y_extra, D.predict_memmap(model, X_extra, idx_extra).argmax(1))
        return (1 - extra_w) * aptos_qwk(model) + extra_w * eyepacs_qwk
    return mixed_score


def train_one(kind: str, X, tr_idx, y_tr, va_idx, y_va, cfg: dict, n_classes_w: int, extra_val=None):
    """Phase 1 (last layer only), then phase 2 (fine-tuning). Keeps the weights of the best epoch."""
    import tensorflow as tf

    class BestKeeper(tf.keras.callbacks.Callback):
        """After every epoch: compute the score, remember the best weights, stop when it stops improving."""

        def __init__(self, score, patience):
            super().__init__()
            self.score = score
            self.patience = patience
            self.best = -math.inf
            self.best_weights = None
            self.wait = 0
            self.log = []

        def on_epoch_end(self, epoch, logs=None):
            loss = float((logs or {}).get("loss", float("nan")))
            if self.score is None:                  # all-data model: fixed epochs, nothing to choose on
                self.log.append({"phase": self.phase, "epoch": epoch, "loss": loss})
                return
            s = float(self.score(self.model))
            self.log.append({"phase": self.phase, "epoch": epoch, "val_score": s, "loss": loss})
            print(f"  [{self.phase}] epoch {epoch}: val_score={s:.4f}")
            if s > self.best + 1e-4:
                self.best = s
                self.best_weights = self.model.get_weights()
                self.wait = 0
            else:
                self.wait += 1
                if self.wait >= self.patience:
                    self.model.stop_training = True

    model, backbone = build_model(kind, cfg["img_size"], cfg["dropout"], cfg["weights"])
    weights = balanced_sample_weights(y_tr, cfg["class_weight_power"], n_classes_w)
    labels = np.asarray(y_tr, dtype=np.int32)
    train_ds = D.make_dataset(X, tr_idx, labels, weights, cfg["batch_size"], training=True,
                              augment=cfg["augment"], seed=cfg["seed"])
    score = None
    if len(va_idx) > 0:
        score = make_score_fn(X, va_idx, y_va, extra_val, cfg.get("extra_val_weight", 0.0))
    keeper = BestKeeper(score, cfg["patience"])
    quick = cfg["quick_test"]

    # phase 1: only the new last layer learns
    keeper.phase = "head"
    _compile(model, kind, cfg["lr_head"])
    model.fit(train_ds, epochs=1 if quick else cfg["epochs_head"], callbacks=[keeper], verbose=2)

    # phase 2: the backbone learns too, with a learning rate that falls along a cosine curve
    keeper.phase = "finetune"
    keeper.wait = 0
    _unfreeze(backbone, cfg["finetune_layers"])
    steps = math.ceil(len(tr_idx) / cfg["batch_size"]) * max(1, cfg["epochs_ft"])
    _compile(model, kind, tf.keras.optimizers.schedules.CosineDecay(cfg["lr_ft"], steps))
    n_epochs = cfg.get("ft_stop_epoch") or cfg["epochs_ft"]
    model.fit(train_ds, epochs=1 if quick else n_epochs, callbacks=[keeper], verbose=2)

    if keeper.best_weights is not None:
        model.set_weights(keeper.best_weights)
    return model, {"best_val_score": keeper.best, "epochs": keeper.log}


def _code_version() -> str:
    """The code commit, written next to the code on Kaggle (CODE_VERSION.txt)."""
    path = D.find_file("CODE_VERSION.txt", required=False)
    return open(path).read().strip() if path else "unknown"


# ---------------------------------------------------------------- one run
def add_eyepacs(cfg: dict, X, tr_idx, y_tr, fold: int):
    """Mixed training: the APTOS training images plus EyePACS images, and EyePACS check images."""
    X_eye, meta_eye = D.load_eyepacs("rest")
    ok = meta_eye.ok.to_numpy().astype(bool)
    pool = np.where(ok & (meta_eye.part == "rtrain").to_numpy())[0]     # EyePACS images we may train on
    rval = np.where(ok & (meta_eye.part == "rval").to_numpy())[0]       # EyePACS images for the epoch score
    grade_eye = meta_eye.grade.to_numpy().astype(np.int64)

    chosen = fraction_subset(pool, grade_eye[pool], min(1.0, cfg["extra_n"] / len(pool)),
                             2000 + 10 * cfg["seed"] + fold)
    check = fraction_subset(rval, grade_eye[rval], min(1.0, cfg["extra_val_max"] / len(rval)), 3000 + fold)

    X_all = D.StackedArrays(X, X_eye)                   # APTOS images first, EyePACS after them
    idx_all = np.concatenate([tr_idx, len(X) + chosen])
    y_all = np.concatenate([y_tr, grade_eye[chosen]])
    extra_val = (X_eye, check, grade_eye[check])
    info = {"n_extra_train": int(len(chosen)), "extra_grades": np.bincount(grade_eye[chosen], minlength=5).tolist(),
            "n_extra_val": int(len(check)), "extra_val_grades": np.bincount(grade_eye[check], minlength=5).tolist()}
    print(f"  mixed training: + {len(chosen)} EyePACS {info['extra_grades']} | rval {len(check)}")
    return X_all, idx_all, y_all, extra_val, info


def score_eyepacs_dev(model, out_dir: str) -> dict:
    """Score the EyePACS dev patients (a check only, never used to choose anything)."""
    X_dev, meta_dev = D.load_eyepacs("dev")
    ok = np.where(meta_dev.ok.to_numpy().astype(bool))[0]
    probs = D.predict_memmap(model, X_dev, ok)
    y = meta_dev.grade.to_numpy().astype(np.int64)[ok]
    np.savez_compressed(os.path.join(out_dir, "eyepacs_dev_preds.npz"), stem=meta_dev.stem.to_numpy().astype(str)[ok],
                        patient=meta_dev.patient.to_numpy().astype(str)[ok], y=y, probs5=probs)
    report = M.full_report(y, probs.argmax(1), 1.0 - probs[:, 0], probs[:, 2:].sum(1), n_boot=200)
    print(f"  EyePACS dev: QWK {report['qwk']:.4f}  referable sens/spec "
          f"{report['referable_sens']:.3f}/{report['referable_spec']:.3f}")
    return report


def run_fold(cfg: dict, X, meta, fold: int) -> dict:
    """Train on every fold except `fold`, check on `fold` (fold -1: train on all training images)."""
    import tensorflow as tf

    start_time = time.time()
    set_seeds(cfg["seed"] + fold)
    rid = run_id(cfg, fold)
    out_dir = os.path.join(cfg["out_dir"], rid)
    os.makedirs(out_dir, exist_ok=True)

    # 1. which APTOS images to train on and which to check on
    tr_idx, va_idx = D.fold_indices(meta, fold)
    if cfg["quick_test"]:
        tr_idx = quick_subset(tr_idx, 64, cfg["seed"])
        va_idx = quick_subset(va_idx, 48, cfg["seed"])
    grade = meta.grade.to_numpy().astype(np.int64)
    y_tr, y_va = grade[tr_idx], grade[va_idx]
    print(f"\n=== {rid}: train {len(tr_idx)} {np.bincount(y_tr, minlength=5)} | "
          f"val {len(va_idx)} {np.bincount(y_va, minlength=5)}")

    # 2. add the EyePACS images
    X_fit, idx_fit, y_fit, extra_val, extra_info = add_eyepacs(cfg, X, tr_idx, y_tr, fold)

    # 3. train
    model, history = train_one("softmax5", X_fit, idx_fit, y_fit, va_idx, y_va, cfg, 5, extra_val)

    # 4. predictions and scores for the left-out fold
    report = None
    if len(va_idx) > 0:
        res = summarize_predictions(y_va, D.predict_memmap(model, X, va_idx))
        np.savez_compressed(os.path.join(out_dir, "oof_preds.npz"), id_code=meta.id_code.to_numpy().astype(str)[va_idx],
                            fold=fold, seed=cfg["seed"], candidate=cfg["candidate"], **res)
        report = M.full_report(res["y_true"], res["pred"], res["score_dr"], res["score_ref"], n_boot=200)

    dev_report = score_eyepacs_dev(model, out_dir) if cfg.get("eval_eyepacs_dev") else None

    # 5. save the model and a record of the run
    if cfg["save_model"]:
        model.save(os.path.join(out_dir, f"{rid}_model.keras"))
    record = {
        "run_id": rid, "candidate": cfg["candidate"], "fold": fold, "seed": cfg["seed"],
        "img_size": cfg["img_size"], "quick_test": cfg["quick_test"], "tta": False,
        "config": cfg, "code_version": _code_version(),
        "data": {"n_train": int(len(tr_idx)), "n_val": int(len(va_idx)),
                 "meta_rows": int(len(meta)), "split_counts": meta.split.value_counts().to_dict()},
        "metrics": report, "test_metrics": None, "history": {"model": history},
        "extra_data": extra_info, "eyepacs_dev_metrics": dev_report,
        "env": {"tf": tf.__version__, "python": platform.python_version(),
                "gpus": [gpu.name for gpu in tf.config.list_physical_devices("GPU")]},
        "duration_s": round(time.time() - start_time, 1),
    }
    # the all-data model has no fold scores: a separate file name keeps the cross-validation tables clean
    with open(os.path.join(out_dir, "run.json" if fold >= 0 else "full_run.json"), "w") as f:
        json.dump(record, f, indent=2, default=float)
    if report:
        print(f"=== {rid}: QWK={report['qwk']:.4f}  referable sens/spec="
              f"{report['referable_sens']:.3f}/{report['referable_spec']:.3f}  ({record['duration_s']}s)")
    else:
        print(f"=== {rid}: trained on the full pool for fixed epochs ({record['duration_s']}s)")
    tf.keras.backend.clear_session()
    return record


def main(overrides: dict | None = None):
    """Train every fold in cfg["folds"]. overrides change the DEFAULTS above."""
    cfg = {**DEFAULTS, **(overrides or {})}
    if cfg["extra_data"] != "eyepacs" or cfg["candidate"] != "B":
        raise ValueError("this script trains only the final recipe (model B with EyePACS mixed training); "
                         "the other experiments are in archive/experiments/")

    import tensorflow as tf
    if cfg["mixed_precision"] and tf.config.list_physical_devices("GPU"):
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    X, meta = D.load(cfg["data_dir"])
    D.check_splits(meta)
    assert X.shape[1] == cfg["img_size"], f"arrays are {X.shape[1]}px, config wants {cfg['img_size']}"
    print("TF", tf.__version__, "| GPU:", tf.config.list_physical_devices("GPU"), "| config:", json.dumps(cfg))
    return [run_fold(cfg, X, meta, fold) for fold in cfg["folds"]]


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", help="JSON file with changes to DEFAULTS")
    args = parser.parse_args()
    main(json.load(open(args.config)) if args.config else None)
