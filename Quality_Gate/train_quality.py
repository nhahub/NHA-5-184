"""
Training the image-quality gate (Good / Usable / Reject, EyeQ labels). Runs on a Kaggle GPU.

The recipe:
    model     EfficientNetB0 (ImageNet weights) -> average pooling -> dropout 0.3 -> 3-class softmax, 224 x 224
    data      quality_u8.npy + quality_meta.csv from the rg-quality-data kernel, split by patient:
                qtrain  EyePACS "rest" patients, to learn from
                qval    EyePACS "rest" patients, to pick the best epoch
                qtest   EyePACS dev patients, scored once at the end (nothing is chosen on them)
              The EyePACS held-out TEST patients are not in the file at all.
    phase 1   2 epochs, backbone frozen, learning rate 1e-3
    phase 2   up to 10 epochs, whole backbone, learning rate 1e-4 falling along a cosine curve
    best epoch the epoch with the best macro-F1 on qval
    augment   flips and quarter turns only: changing brightness or contrast would change the very
              thing the labels describe
    seeds     42, 7 and 1234 (to see the spread); the app uses seed 42, chosen beforehand

How it was run:  main()   (kernel rg-quality-train)
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

PROJECT_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_FOLDER, "DR_Classification"))                # data loading, metrics
sys.path.insert(0, os.path.join(PROJECT_FOLDER, "DR_Classification", "training"))    # model-building helpers
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))                        # this folder
import quality_metrics as Q                          # noqa: E402
import train as T                                    # noqa: E402   (shared model-building helpers)
from data import aptos_v2 as D                       # noqa: E402

DEFAULTS = dict(seeds=[42, 7, 1234], batch=64, epochs_head=2, epochs_ft=10, lr_head=1e-3, lr_ft=1e-4, dropout=0.3,
                class_weight_power=0.5, patience=4, out_dir="/kaggle/working/runs", quick_test=False)


def augment(images, rng):
    """(N, S, S, 3) uint8 -> each image turned by a random multiple of 90 degrees, and flipped half the time."""
    out = np.empty_like(images)
    for i, img in enumerate(images):
        img = np.rot90(img, int(rng.integers(4)))
        out[i] = img[:, ::-1] if rng.random() < 0.5 else img
    return out


def dataset(X, idx, y, w, batch, seed, training):
    """A tf.data pipeline that reads the images from the stored array batch by batch."""
    import tensorflow as tf
    rng = np.random.default_rng(seed)
    ds = tf.data.Dataset.from_tensor_slices((idx.astype(np.int64), y.astype(np.int32), w.astype(np.float32)))
    if training:
        ds = ds.shuffle(len(idx), seed=seed, reshuffle_each_iteration=True)
    size = X.shape[1]

    def load(batch_idx):
        """Read one batch of images from the stored array (turned and flipped when training)."""
        order = np.argsort(batch_idx)
        images = np.empty((len(batch_idx), size, size, 3), np.uint8)
        images[order] = X[np.sort(batch_idx)]                # sorted reads are faster on a memory-mapped file
        if training:
            images = augment(images, rng)
        return images.astype(np.float32)

    def to_tensors(batch_idx, labels, weights):
        """Turn the batch reader into a TensorFlow step and tell TensorFlow the image size."""
        images = tf.numpy_function(load, [batch_idx], tf.float32)
        images.set_shape([None, size, size, 3])
        return images, labels, weights

    return ds.batch(batch).map(to_tensors, num_parallel_calls=1).prefetch(2)


def run_seed(cfg, X, meta, seed):
    """Train one quality model with one seed; save it with its predictions and scores."""
    import tensorflow as tf
    start_time = time.time()
    T.set_seeds(seed)
    quality = meta.quality.to_numpy().astype(int)
    idx = {part: np.flatnonzero((meta.split == part).to_numpy()) for part in ("qtrain", "qval", "qtest")}
    if cfg["quick_test"]:
        idx = {part: v[::max(1, len(v) // 200)] for part, v in idx.items()}

    model, backbone = T.build_model("softmax3", X.shape[1], cfg["dropout"])
    weights = T.balanced_sample_weights(quality[idx["qtrain"]], cfg["class_weight_power"], 3)
    train_ds = dataset(X, idx["qtrain"], quality[idx["qtrain"]], weights, cfg["batch"], seed, True)
    log = []
    best = {"score": -1.0, "weights": None, "wait": 0}

    class KeepBest(tf.keras.callbacks.Callback):
        """After every epoch: macro-F1 on qval; remember the best weights; stop when it stops improving."""

        def on_epoch_end(self, epoch, logs=None):
            """Called by Keras after every epoch: macro-F1 on qval, keep the best weights, stop early."""
            probs = D.predict_memmap(self.model, X, idx["qval"])
            score = Q.macro_f1(quality[idx["qval"]], probs.argmax(1))
            log.append({"phase": self.phase, "epoch": epoch, "qval_macro_f1": score, "loss": float(logs["loss"])})
            print(f"  [{self.phase}] epoch {epoch}: qval macro-F1 {score:.4f}")
            if score > best["score"] + 1e-4:
                best.update(score=score, weights=self.model.get_weights(), wait=0)
            else:
                best["wait"] += 1
                if best["wait"] >= cfg["patience"]:
                    self.model.stop_training = True

    keeper = KeepBest()

    # phase 1: only the new last layer learns
    keeper.phase = "head"
    best["wait"] = 0
    T._compile(model, "softmax3", cfg["lr_head"])
    model.fit(train_ds, epochs=1 if cfg["quick_test"] else cfg["epochs_head"], callbacks=[keeper], verbose=2)

    # phase 2: whole network learns, cosine learning rate
    keeper.phase = "finetune"
    best["wait"] = 0
    T._unfreeze(backbone, -1)
    steps = int(np.ceil(len(idx["qtrain"]) / cfg["batch"])) * cfg["epochs_ft"]
    T._compile(model, "softmax3", tf.keras.optimizers.schedules.CosineDecay(cfg["lr_ft"], steps))
    model.fit(train_ds, epochs=1 if cfg["quick_test"] else cfg["epochs_ft"], callbacks=[keeper], verbose=2)
    model.set_weights(best["weights"])

    # predictions, scores and the model file
    out_dir = os.path.join(cfg["out_dir"], f"quality_s{seed}")
    os.makedirs(out_dir, exist_ok=True)
    record = {"run_id": f"quality_s{seed}", "seed": seed, "config": cfg, "code_version": T._code_version(),
              "n": {part: int(len(v)) for part, v in idx.items()}, "epochs": log, "best_qval_macro_f1": best["score"]}
    for part in ("qval", "qtest"):
        probs = D.predict_memmap(model, X, idx[part])
        np.savez_compressed(os.path.join(out_dir, f"{part}_preds.npz"),
                            stem=meta.stem.to_numpy().astype(str)[idx[part]],
                            patient=meta.patient.to_numpy().astype(str)[idx[part]],
                            y=quality[idx[part]], probs3=probs,
                            dr_grade=meta.dr_grade.to_numpy().astype(int)[idx[part]])
        record[part] = Q.report(quality[idx[part]], probs)
    model.save(os.path.join(out_dir, f"quality_b0_224_s{seed}.keras"), include_optimizer=False)
    record["duration_s"] = round(time.time() - start_time, 1)
    with open(os.path.join(out_dir, "quality_run.json"), "w") as f:
        json.dump(record, f, indent=1, default=float)
    print(f"=== seed {seed}: qval F1 {best['score']:.4f} | qtest {record['qtest']['accuracy']:.4f} acc, "
          f"{record['qtest']['macro_f1']:.4f} F1 ({record['duration_s']:.0f}s)")
    tf.keras.backend.clear_session()
    return record


def main(overrides=None):
    """Train one model per seed in cfg["seeds"]."""
    import pandas as pd
    import tensorflow as tf
    cfg = {**DEFAULTS, **(overrides or {})}
    if tf.config.list_physical_devices("GPU"):
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    path = D.find_file("quality_u8.npy")
    X = np.load(path, mmap_mode="r")
    meta = pd.read_csv(os.path.join(os.path.dirname(path), "quality_meta.csv"), dtype={"patient": str})

    # guards: the three parts exist, and no patient is in two parts
    assert len(X) == len(meta) and set(meta.split) == {"qtrain", "qval", "qtest"}
    for a, b in (("qtrain", "qval"), ("qtrain", "qtest"), ("qval", "qtest")):
        assert not set(meta.patient[meta.split == a]) & set(meta.patient[meta.split == b]), (a, b)
    print("TF", tf.__version__, "|", meta.split.value_counts().to_dict())
    return [run_seed(cfg, X, meta, seed) for seed in cfg["seeds"]]
