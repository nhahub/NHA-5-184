"""
Reading the prepared training images and feeding them to the model.

The images were prepared once on Kaggle (kernel rg-data-v2) and stay there (never downloaded):
    aptos_v2_u8.npy     all images, (N, S, S, 3) uint8 = preprocess_rgb output * 255, stored without loss
    aptos_v2_meta.csv   one row per image, same order: id_code, grade, dup_group, split, fold
                        split: "train", "test" or "dropped"; fold 0..4 for training images, else -1
EyePACS images come in the same format (eyepacs_rest_u8.npy, eyepacs_dev_u8.npy, from rg-eyepacs-data).
The model gets the images as float32 0..255 (EfficientNet rescales them itself).

Main functions:
    load / load_eyepacs     open the image arrays without loading them into memory (memory-mapped)
    fold_indices            which images train and which check, for one cross-validation fold
    check_splits            guard: copies of the same photo never end up in two different parts
    augment_batch           random flips, turns and small brightness changes, inside the retina only
    make_dataset            tf.data pipeline that reads the images batch by batch
    predict_memmap          model predictions for many images, batch by batch
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

IMAGES_FILE = "aptos_v2_u8.npy"
META_FILE = "aptos_v2_meta.csv"
KAGGLE_ROOTS = ("/kaggle/input", "/kaggle/working")
BACKGROUND_MAX = 12.0  # darker pixels = black background


# --- locating inputs ---
def data_roots():
    """Folders searched for inputs. Kaggle by default; elsewhere (e.g. Colab) set RG_DATA_ROOTS
    to a list of folders separated by os.pathsep (":" on Linux), e.g. "/content/data:/content/code"."""
    env = os.environ.get("RG_DATA_ROOTS")
    return tuple(p for p in env.split(os.pathsep) if p) if env else KAGGLE_ROOTS


def find_file(name: str, roots=None, required: bool = True):
    """Recursive search (Kaggle mounts inputs under competitions/, datasets/, notebooks/ ...)."""
    roots = roots or data_roots()
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, _, files in os.walk(root):
            if name in files:
                return os.path.join(dirpath, name)
    if required:
        raise FileNotFoundError(f"{name} not found under {roots}")
    return None


def load(data_dir: str | None = None):
    """-> (X memmap uint8 (N,S,S,3), meta DataFrame)."""
    img_path = os.path.join(data_dir, IMAGES_FILE) if data_dir else find_file(IMAGES_FILE)
    meta_path = os.path.join(os.path.dirname(img_path), META_FILE)
    X = np.load(img_path, mmap_mode="r")
    meta = pd.read_csv(meta_path)
    assert len(meta) == len(X), f"meta rows {len(meta)} != images {len(X)}"
    assert X.dtype == np.uint8, X.dtype
    return X, meta


def check_splits(meta: pd.DataFrame) -> None:
    """Leakage guards: no dup-group may appear in two different splits or two different folds."""
    used = meta[meta.split != "dropped"]
    per_group = used.groupby("dup_group").split.nunique()
    assert (per_group <= 1).all(), f"dup groups crossing splits: {per_group[per_group > 1].index[:10].tolist()}"
    tr = used[used.split == "train"]
    per_group_fold = tr.groupby("dup_group").fold.nunique()
    assert (per_group_fold <= 1).all(), "dup groups crossing folds"
    assert meta.id_code.is_unique


def fold_indices(meta: pd.DataFrame, fold: int):
    """Row numbers of the training images (all folds except `fold`) and of the check images (`fold`)."""
    tr = meta.index[(meta.split == "train") & (meta.fold != fold)].to_numpy()
    va = meta.index[(meta.split == "train") & (meta.fold == fold)].to_numpy()
    return tr, va


def test_indices(meta: pd.DataFrame):
    """Row numbers of the held-out test images."""
    return meta.index[meta.split == "test"].to_numpy()


# --- augmentation (numpy, seeded) ---
def augment_batch(imgs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random flips, quarter turns and small contrast/brightness changes for training.
    The black background stays black (changes apply inside the retina only)."""
    out = np.empty_like(imgs)
    for j in range(len(imgs)):
        img = imgs[j]
        background = img.max(axis=-1, keepdims=True) <= BACKGROUND_MAX
        if rng.random() < 0.5:                                  # left-right flip (image and its background)
            img = img[:, ::-1]
            background = background[:, ::-1]
        if rng.random() < 0.5:                                  # up-down flip
            img = img[::-1, :]
            background = background[::-1, :]
        turns = int(rng.integers(4))                            # 0, 90, 180 or 270 degrees
        img = np.rot90(img, turns)
        background = np.rot90(background, turns)
        img = img * rng.uniform(0.9, 1.1) + rng.uniform(-10, 10)  # contrast, then brightness
        out[j] = np.where(background, 0.0, np.clip(img, 0, 255))
    return out


def tta_views(imgs: np.ndarray):
    """4 deterministic views (identity, h-flip, v-flip, both) for test-time augmentation."""
    return [imgs, imgs[:, :, ::-1], imgs[:, ::-1, :], imgs[:, ::-1, ::-1]]


# --- tf.data ---
class StackedArrays:
    """Read several (N_i, S, S, 3) arrays/memmaps as ONE array without copying them.
    Index i < len(a0) reads a0[i], the next len(a1) indices read a1, and so on.
    Used for mixed training: APTOS images first (so APTOS indices stay valid), EyePACS after."""

    def __init__(self, *arrays):
        """Remember the arrays and where each one starts in the combined numbering."""
        assert len({a.shape[1:] for a in arrays}) == 1, "all arrays need the same image size"
        self.arrays = arrays
        self.offsets = np.cumsum([0] + [len(a) for a in arrays])
        self.shape = (int(self.offsets[-1]),) + tuple(arrays[0].shape[1:])
        self.dtype = arrays[0].dtype

    def __len__(self):
        """Total number of images in all arrays together."""
        return self.shape[0]

    def __getitem__(self, idx):
        """Read one image or a list of images, from whichever array they belong to."""
        if np.isscalar(idx):
            k = int(np.searchsorted(self.offsets, idx, side="right")) - 1
            return self.arrays[k][int(idx) - self.offsets[k]]
        idx = np.asarray(idx, dtype=np.int64)
        out = np.empty((len(idx),) + self.shape[1:], self.dtype)
        src = np.searchsorted(self.offsets, idx, side="right") - 1
        for k, a in enumerate(self.arrays):
            m = src == k
            if m.any():
                out[m] = a[idx[m] - self.offsets[k]]
        return out


def load_eyepacs(part: str, data_dir: str | None = None):
    """part 'rest' (mixed-training pool: meta.part in {rtrain, rval}) or 'dev' (scoring only).
    -> (X memmap uint8, meta DataFrame) from the rg-eyepacs-data kernel output."""
    img_path = os.path.join(data_dir, f"eyepacs_{part}_u8.npy") if data_dir else find_file(f"eyepacs_{part}_u8.npy")
    X = np.load(img_path, mmap_mode="r")
    meta = pd.read_csv(os.path.join(os.path.dirname(img_path), f"eyepacs_{part}_meta.csv"), dtype={"patient": str})
    assert len(meta) == len(X)
    return X, meta


def make_dataset(X, indices, labels=None, sample_weights=None, batch_size: int = 32,
                 training: bool = False, augment: bool = False, seed: int = 42):
    """Memmap -> tf.data via numpy_function (same pattern as the v1 scripts, uint8 storage).
    Yields x, or (x, y), or (x, y, w)."""
    import tensorflow as tf  # lazy: keeps this module importable locally without TF

    indices = np.asarray(indices, dtype=np.int64)
    S = X.shape[1]
    aug_rng = np.random.default_rng(seed)

    tensors = [indices]
    if labels is not None:
        tensors.append(np.asarray(labels))
    if sample_weights is not None:
        tensors.append(np.asarray(sample_weights, dtype=np.float32))
    ds = tf.data.Dataset.from_tensor_slices(tuple(tensors))
    if training:
        ds = ds.shuffle(len(indices), seed=seed, reshuffle_each_iteration=True)

    def _load(idx):
        """Read one batch of images from the stored array (augmented when training)."""
        order = np.argsort(idx)                       # sorted reads are faster on memmap
        imgs = np.empty((len(idx), S, S, 3), np.float32)
        imgs[order] = X[np.sort(idx)]
        return augment_batch(imgs, aug_rng) if augment else imgs

    def load_batch(idx, *rest):
        """Turn the batch reader into a TensorFlow step and tell TensorFlow the image size."""
        images = tf.numpy_function(_load, [idx], tf.float32)
        images.set_shape([None, S, S, 3])
        return (images, *rest) if rest else images

    ds = ds.batch(batch_size).map(load_batch, num_parallel_calls=1)
    return ds.prefetch(2)


def predict_memmap(model, X, indices, batch_size: int = 64, tta: bool = False) -> np.ndarray:
    """Batched prediction straight from the memmap (optionally averaged over 4 TTA views)."""
    indices = np.asarray(indices, dtype=np.int64)
    outs = []
    for i in range(0, len(indices), batch_size):
        b = np.asarray(X[np.sort(indices[i:i + batch_size])], dtype=np.float32)
        b = b[np.argsort(np.argsort(indices[i:i + batch_size]))]   # restore requested order
        n = len(b)
        if n < batch_size:      # pad to a fixed shape: avoids tf.function retracing on the last batch
            b = np.concatenate([b, np.zeros((batch_size - n,) + b.shape[1:], b.dtype)])
        views = tta_views(b) if tta else [b]
        outs.append(np.mean([np.asarray(model.predict_on_batch(np.ascontiguousarray(v))) for v in views], axis=0)[:n])
    return np.concatenate(outs, axis=0)
