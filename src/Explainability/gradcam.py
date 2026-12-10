from __future__ import annotations

import cv2
import numpy as np

from lesion_overlap import retina_mask

LAST_CONV = "top_activation"


def _parts(model):
    import tensorflow as tf
    backbone = next(layer for layer in model.layers if isinstance(layer, tf.keras.Model))
    dense = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Dense)][-1]
    return backbone, dense


def _feature_model(backbone):
    import tensorflow as tf
    return tf.keras.Model(backbone.inputs, backbone.get_layer(LAST_CONV).output)


def gradcam(model, image_0_255: np.ndarray, target="pred", feature_model=None):
    import tensorflow as tf
    backbone, dense = _parts(model)
    if feature_model is None:
        feature_model = _feature_model(backbone)
    x = tf.convert_to_tensor(np.asarray(image_0_255, np.float32)[None])
    dense_weights = tf.cast(dense.weights[0], tf.float32)
    dense_bias = tf.cast(dense.weights[1], tf.float32)

    feature_maps = tf.cast(feature_model(x, training=False), tf.float32)

    with tf.GradientTape() as tape:
        tape.watch(feature_maps)
        pooled = tf.reduce_mean(feature_maps, axis=(1, 2))
        logits = pooled @ dense_weights + dense_bias
        probs = tf.nn.softmax(logits)
        if target == "pred":
            target = int(tf.argmax(probs[0]))
        if target == "referable":
            score = tf.math.log(tf.reduce_sum(probs[:, 2:], axis=1) + 1e-7)
        else:
            score = logits[:, int(target)]

    grads = tape.gradient(score, feature_maps)[0]

    map_weights = tf.reduce_mean(grads, axis=(0, 1))
    heatmap = tf.nn.relu(tf.reduce_sum(feature_maps[0] * map_weights, axis=-1)).numpy()

    size = image_0_255.shape[0]
    heatmap = cv2.resize(heatmap, (size, size), interpolation=cv2.INTER_LINEAR)
    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()
    return heatmap.astype(np.float32), probs.numpy()[0], target


def overlay(image_0_255: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    img = np.clip(np.asarray(image_0_255, np.float32), 0, 255).astype(np.uint8)
    colours = cv2.applyColorMap(np.uint8(255 * np.clip(heatmap, 0, 1)), cv2.COLORMAP_JET)
    colours = cv2.cvtColor(colours, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(img, 1 - alpha, colours, alpha, 0)
    outside_eye = ~retina_mask(img)
    blended[outside_eye] = img[outside_eye]
    return blended


def _ranks(values: np.ndarray) -> np.ndarray:
    _, position, counts = np.unique(values.ravel(), return_inverse=True, return_counts=True)
    average_rank = np.cumsum(counts) - (counts - 1) / 2.0
    return average_rank[position.ravel()]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    rank_a = _ranks(a)
    rank_b = _ranks(b)
    rank_a -= rank_a.mean()
    rank_b -= rank_b.mean()
    return float((rank_a * rank_b).sum() / np.sqrt((rank_a ** 2).sum() * (rank_b ** 2).sum()))


def randomized_copy(model, level: str = "all", seed: int = 0):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    random_model = tf.keras.models.clone_model(model)

    if level == "all":
        trained_backbone = _parts(model)[0]
        random_backbone = _parts(random_model)[0]
        for trained, random_layer in zip(trained_backbone.layers, random_backbone.layers):
            if isinstance(trained, tf.keras.layers.Normalization) and trained.get_weights():
                random_layer.set_weights(trained.get_weights())
        return random_model

    for trained, random_layer in zip(model.layers, random_model.layers):
        if isinstance(trained, tf.keras.Model):
            for inner, random_inner in zip(trained.layers, random_layer.layers):
                is_top_block = inner.name.startswith(("block7", "top_"))
                if level == "top" and is_top_block:
                    continue
                if inner.get_weights():
                    random_inner.set_weights(inner.get_weights())
        elif trained.get_weights() and not isinstance(trained, tf.keras.layers.Dense):
            random_layer.set_weights(trained.get_weights())
    return random_model


def randomization_check(model, images_0_255, target="pred", levels=("head", "top", "all"), retina_fn=None) -> dict:
    features = _feature_model(_parts(model)[0])
    maps, targets, masks = [], [], []
    for img in images_0_255:
        heatmap, _, used = gradcam(model, img, target, features)
        maps.append(heatmap)
        targets.append(used)
        masks.append(retina_fn(img) if retina_fn else np.ones(heatmap.shape, bool))

    def correlation(a, b, mask):
        if np.ptp(a[mask]) > 0 and np.ptp(b[mask]) > 0:
            return spearman(a[mask], b[mask])
        return float("nan")

    out = {"n": len(maps),
           "between_images": [correlation(maps[i], maps[i - 1], masks[i] & masks[i - 1])
                              for i in range(1, len(maps))]}
    for level in levels:
        random_model = randomized_copy(model, level)
        random_features = _feature_model(_parts(random_model)[0])
        out[level] = []
        for trained_map, img, used, mask in zip(maps, images_0_255, targets, masks):
            random_map = gradcam(random_model, img, used, random_features)[0]
            out[level].append(correlation(trained_map, random_map, mask))
    return out