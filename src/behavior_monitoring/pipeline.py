import time
from collections import Counter

import numpy as np
import torch

from src.behavior_monitoring.behavior_predict import (
    load_behavior_model,
    normalize_windows,
    predict_behavior_batch,
)
from src.behavior_monitoring.prediction_result import BehaviorResult

from src.explainability.gradcam_utils import GradCAM1D

from src.config.settings import BEHAVIOR_CLASS_LABELS
from src.database import records_db

from utils.system_utils import logger, set_seed


class BehaviorMonitoringPipeline:
    """Runs long-term behavior recognition on an uploaded .npz file of
    IMU windows for a cow. Mirrors GaitLamenessPipeline's shape: a cached,
    architecture-specific model is loaded once, and predict() optionally
    logs the result against a cow_id so it shows up in the Cow Dashboard's
    behavior history.

    Unlike gait, a behavior .npz file usually holds many consecutive
    windows rather than one reading, so predict() reports the
    majority-vote behavior across all windows in the file (see
    BehaviorResult for the full per-window breakdown), and Grad-CAM
    (result.gradcam) explains one representative window rather than all
    of them -- see BehaviorResult's docstring for why.

    Grad-CAM target layer: self.model.cnn[-1], the last layer of the
    shared CNN front end (a MaxPool1d), same hook point convention as
    GaitLamenessPipeline's self.gait_model.conv[-1]. This works for all
    three architectures in model.py (CNNGRU/CNNLSTM/CNNTransformer) since
    they all build that front end via the same _make_cnn_frontend().
    """

    def __init__(self, architecture: str = "cnn_gru", device: str = "cpu"):
        self.architecture = architecture
        self.device = device

        set_seed(42)

        print(f"Loading behavior model ({architecture})...")
        self.model = load_behavior_model(architecture, device)

        self.gradcam = GradCAM1D(
            self.model,
            self.model.cnn[-1]
        )

    def predict(self, npz_path, cow_id=None) -> BehaviorResult:
        """If cow_id is given, the reading is also logged to the per-cow
        behavior_history table (records_db.log_behavior_reading) so it
        shows up on the Cow Dashboard. Pass cow_id=None (default) for a
        one-off prediction that isn't attached to any animal."""

        start_time = time.perf_counter()

        # =====================================================
        # LOAD DATA
        # =====================================================

        data = np.load(npz_path)

        if "X" in data:
            X = data["X"]
        else:
            X = data[list(data.keys())[0]]

        # A single window (SEQ_LEN, 4) uploaded on its own -> treat as a
        # batch of one, same convention as a multi-window file.
        if X.ndim == 2:
            X = X[np.newaxis, ...]

        # =====================================================
        # NORMALIZATION (fixed train-split stats, not per-sample)
        # =====================================================

        X = normalize_windows(X)

        # =====================================================
        # PREDICTION (per-window, then majority vote)
        # =====================================================

        window_preds, window_confs = predict_behavior_batch(X, self.model, self.device)

        window_labels = [BEHAVIOR_CLASS_LABELS[p] for p in window_preds]

        label_counts = Counter(window_labels)
        majority_label, _ = label_counts.most_common(1)[0]

        mean_confidence = float(
            np.mean([c for lbl, c in zip(window_labels, window_confs) if lbl == majority_label])
        )

        # =====================================================
        # GRAD-CAM (one representative window: the first one that
        # actually got the majority label, not just window 0 -- window 0
        # might be a minority-vote outlier and explaining that would be
        # explaining a different prediction than the one being reported)
        # =====================================================

        gradcam = None
        representative_signal = None
        representative_window_index = None

        if len(window_labels) > 0:
            representative_window_index = next(
                i for i, lbl in enumerate(window_labels) if lbl == majority_label
            )

            window_tensor = torch.tensor(
                X[representative_window_index:representative_window_index + 1],
                dtype=torch.float32
            ).to(self.device)

            # Grad-CAM needs gradients flowing through the forward pass, so
            # this intentionally does NOT run under torch.no_grad() (unlike
            # predict_behavior_batch() above).
            self.model.eval()
            gradcam = self.gradcam.generate(window_tensor)

            representative_signal = X[representative_window_index]

        inference_time = time.perf_counter() - start_time

        logger.info(
            f"Behavior={majority_label} | "
            f"MeanConfidence={mean_confidence:.3f} | "
            f"Windows={len(window_labels)} | "
            f"Architecture={self.architecture} | "
            f"Inference={inference_time:.3f}s"
        )

        # =====================================================
        # LOG TO PER-COW HISTORY (only if this reading is attached to a cow)
        # =====================================================

        if cow_id is not None:
            records_db.log_behavior_reading(
                cow_id=cow_id,
                behavior_label=majority_label,
                confidence=mean_confidence,
                model_used=self.architecture,
                source_file=npz_path,
            )

        # =====================================================
        # RETURN
        # =====================================================

        return BehaviorResult(
            behavior_label=majority_label,
            confidence=mean_confidence,
            architecture=self.architecture,
            num_windows=len(window_labels),
            window_labels=window_labels,
            window_confidences=window_confs,
            behavior_distribution=dict(label_counts),
            inference_time=inference_time,
            gradcam=gradcam,
            representative_signal=representative_signal,
            representative_window_index=representative_window_index,
        )
