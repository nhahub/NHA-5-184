"""
Grad-CAM heatmap: which parts of the photo pushed the model towards its answer? (Selvaraju et al., 2017)

How to use it:
    heatmap, probs, target = gradcam(model, prepared_image, target="referable")
    picture = overlay(prepared_image, heatmap)        # heatmap drawn on top of the photo

The steps for one photo:
    1. run the photo through the EfficientNet backbone up to its last convolution layer ("top_activation")
    2. apply the model's last layers by hand: average each feature map, then the dense layer
    3. take the gradient of the chosen score with respect to the feature maps
    4. weight each feature map by its average gradient, add them up, keep only positive values (ReLU)
    5. enlarge the 12 x 12 result to the photo size and scale it to 0..1
Step 2 is done by hand because the backbone is a model inside our model, and Keras cannot give
gradients for a layer inside it through the outer model.

Targets (the score being explained):
    "referable"  log P(grade >= 2): why did the model refer this eye?   (the app's default)
    "pred"       the predicted grade
    0..4         one specific grade
"""
from __future__ import annotations

import cv2
import numpy as np

from .lesion_overlap import retina_mask

LAST_CONV = "top_activation"                    # name of the backbone's last convolution layer


def _parts(model):
    """The two pieces Grad-CAM needs: the backbone (EfficientNet) and the final dense layer."""
    import tensorflow as tf
    backbone = next(layer for layer in model.layers if isinstance(layer, tf.keras.Model))
    dense = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Dense)][-1]
    return backbone, dense


def _feature_model(backbone):
    """A small model: photo -> feature maps of the last convolution layer."""
    import tensorflow as tf
    return tf.keras.Model(backbone.inputs, backbone.get_layer(LAST_CONV).output)


def gradcam(model, image_0_255: np.ndarray, target="pred", feature_model=None):
    """Grad-CAM heatmap for ONE prepared photo.

    image_0_255: (384, 384, 3) values 0..255, exactly what the model sees (RetinoGrade.prepare).
    Returns (heatmap (384, 384) in 0..1, the 5 probabilities, the target used).
    """
    import tensorflow as tf
    backbone, dense = _parts(model)
    if feature_model is None:
        feature_model = _feature_model(backbone)
    x = tf.convert_to_tensor(np.asarray(image_0_255, np.float32)[None])
    dense_weights = tf.cast(dense.weights[0], tf.float32)
    dense_bias = tf.cast(dense.weights[1], tf.float32)

    # step 1: feature maps of the last convolution layer, shape (1, 12, 12, channels)
    feature_maps = tf.cast(feature_model(x, training=False), tf.float32)

    with tf.GradientTape() as tape:
        tape.watch(feature_maps)
        # step 2: average pooling and the dense layer (dropout is off when predicting)
        pooled = tf.reduce_mean(feature_maps, axis=(1, 2))
        logits = pooled @ dense_weights + dense_bias
        probs = tf.nn.softmax(logits)
        if target == "pred":
            target = int(tf.argmax(probs[0]))
        if target == "referable":
            score = tf.math.log(tf.reduce_sum(probs[:, 2:], axis=1) + 1e-7)
        else:
            score = logits[:, int(target)]

    # step 3: gradient of the score for every feature map, shape (12, 12, channels)
    grads = tape.gradient(score, feature_maps)[0]

    # step 4: weight of each feature map = its average gradient; weighted sum; keep positive values
    map_weights = tf.reduce_mean(grads, axis=(0, 1))
    heatmap = tf.nn.relu(tf.reduce_sum(feature_maps[0] * map_weights, axis=-1)).numpy()

    # step 5: enlarge to the photo size and scale to 0..1
    size = image_0_255.shape[0]
    heatmap = cv2.resize(heatmap, (size, size), interpolation=cv2.INTER_LINEAR)
    if heatmap.max() > 0:
        heatmap = heatmap / heatmap.max()
    return heatmap.astype(np.float32), probs.numpy()[0], target


def overlay(image_0_255: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """The photo with the heatmap blended on top (blue = low, red = high). The black background stays black."""
    img = np.clip(np.asarray(image_0_255, np.float32), 0, 255).astype(np.uint8)
    colours = cv2.applyColorMap(np.uint8(255 * np.clip(heatmap, 0, 1)), cv2.COLORMAP_JET)
    colours = cv2.cvtColor(colours, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(img, 1 - alpha, colours, alpha, 0)
    outside_eye = ~retina_mask(img)
    blended[outside_eye] = img[outside_eye]
    return blended


# ======================================================================
# Sanity check (analysis only, the app does not use it; Adebayo et al., 2018):
# a faithful heatmap must change when the trained weights are replaced by random ones.
# ======================================================================
def _ranks(values: np.ndarray) -> np.ndarray:
    """Rank of each value (1 = smallest); equal values share their average rank."""
    _, position, counts = np.unique(values.ravel(), return_inverse=True, return_counts=True)
    average_rank = np.cumsum(counts) - (counts - 1) / 2.0
    return average_rank[position.ravel()]


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation of two heatmaps (-1..1).

    Heatmaps hold many zeros (ReLU); they share one average rank, so they add no false correlation.
    """
    rank_a = _ranks(a)
    rank_b = _ranks(b)
    rank_a -= rank_a.mean()
    rank_b -= rank_b.mean()
    return float((rank_a * rank_b).sum() / np.sqrt((rank_a ** 2).sum() * (rank_b ** 2).sum()))


def randomized_copy(model, level: str = "all", seed: int = 0):
    """A copy of the model with some trained weights replaced by random ones.

    level "head" = the dense layer; "top" = dense + last backbone block; "all" = every trained layer.
    The input normalisation is always kept, so the random network still gets correctly scaled input.
    """
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    random_model = tf.keras.models.clone_model(model)      # same layers, new random weights

    if level == "all":
        trained_backbone = _parts(model)[0]
        random_backbone = _parts(random_model)[0]
        for trained, random_layer in zip(trained_backbone.layers, random_backbone.layers):
            if isinstance(trained, tf.keras.layers.Normalization) and trained.get_weights():
                random_layer.set_weights(trained.get_weights())
        return random_model

    # "head" or "top": copy back every trained weight except the ones being randomised
    for trained, random_layer in zip(model.layers, random_model.layers):
        if isinstance(trained, tf.keras.Model):             # the backbone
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
    """Correlation (inside the retina) between the heatmaps of the trained model and of its random copies.

    A faithful heatmap must drop clearly. "between_images" is the reference: the correlation between
    heatmaps of DIFFERENT photos, i.e. what the round shape of the retina alone produces.
    """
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
        return float("nan")                              # a constant map has no ranks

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
