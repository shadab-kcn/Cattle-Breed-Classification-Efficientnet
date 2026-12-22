import matplotlib.pyplot as plt
import numpy as np
import cv2

from src.config.settings import FEATURE_NAMES


# =========================================================
# SHAP SUMMARY
# =========================================================
def plot_shap_summary(shap_values):
    plt.figure(figsize=(8, 5))
    mean_importance = np.mean(np.abs(shap_values), axis=0)

    plt.bar(range(len(FEATURE_NAMES)), mean_importance)
    plt.xticks(range(len(FEATURE_NAMES)), FEATURE_NAMES, rotation=45)

    plt.title("Global SHAP Feature Importance")
    plt.ylabel("Mean Importance")
    plt.tight_layout()
    return plt.gcf()


# =========================================================
# SHAP BAR
# =========================================================
def plot_shap_bar(shap_values, feature_names):
    shap_values = np.array(shap_values)
    importance = np.mean(np.abs(shap_values), axis=0)
    idx = np.argsort(importance)[::-1]

    plt.figure(figsize=(8, 5))
    plt.barh(range(len(idx)), importance[idx])
    plt.yticks(range(len(idx)), [feature_names[i] for i in idx])

    plt.xlabel("Mean |SHAP Value|")
    plt.title("SHAP Feature Importance")
    plt.tight_layout()
    return plt.gcf()


# =========================================================
# TIME SERIES GRADCAM
# =========================================================
def plot_gradcam_over_time(grad_cam, pred_class):
    plt.figure(figsize=(12, 4))
    plt.plot(grad_cam, color="red")

    plt.title(f"Temporal Importance (Class {pred_class})")
    plt.xlabel("Timesteps")
    plt.ylabel("Importance")
    plt.tight_layout()
    return plt.gcf()


# =========================================================
# SIGNAL + GRADCAM
# =========================================================
def overlay_gradcam_on_signals(raw_signal, grad_cam, pred_class, feature_names=None):
    """feature_names defaults to the gait/lameness FEATURE_NAMES (13 channels)
    for backward compatibility -- pass BEHAVIOR_FEATURE_NAMES (4 channels)
    when plotting behavior-monitoring signals instead."""
    names = feature_names if feature_names is not None else FEATURE_NAMES

    num_features = raw_signal.shape[1]
    fig, axes = plt.subplots(num_features, 1, figsize=(12, 2 * num_features), sharex=True)
    axes = np.atleast_1d(axes)

    for f in range(num_features):
        signal = raw_signal[:, f]

        cam = (grad_cam - grad_cam.min()) / (grad_cam.max() - grad_cam.min() + 1e-8)

        axes[f].plot(signal, color="blue")

        axes[f].fill_between(
            np.arange(len(cam)),
            signal.min(),
            signal.max(),
            where=cam > 0,
            color="red",
            alpha=0.25 * cam
        )

        axes[f].set_title(names[f] if f < len(names) else f"Feature {f}")

    plt.suptitle(f"Signal + Attention (Class {pred_class})")
    plt.tight_layout()
    return fig


# =========================================================
# IMAGE GRADCAM
# =========================================================
def plot_gradcam_image(image, cam):
    """image: (H, W, 3) array. Accepts either float in [0, 1] (e.g. from
    gradcam_utils.unnormalize_image) or uint8/float in [0, 255] -- detected
    automatically so callers don't have to remember which scale to pass."""
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = np.float32(heatmap) / 255

    image = np.float32(image)
    if image.max() > 1.0:
        image = image / 255

    # heatmap comes out of cv2 in BGR -- flip to RGB to match `image`.
    heatmap = heatmap[..., ::-1]

    overlay = heatmap * 0.4 + image
    overlay = overlay / np.max(overlay)

    plt.figure(figsize=(8, 8))
    plt.imshow(overlay)
    plt.axis("off")
    plt.title("Grad-CAM")
    plt.tight_layout()
    return plt.gcf()
