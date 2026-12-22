from dataclasses import dataclass, field

import numpy as np


@dataclass
class BehaviorResult:
    """Summary of a behavior reading. An uploaded .npz file for a cow
    typically contains many windows (a stretch of continuous monitoring,
    not a single instant), so behavior_label/confidence are the
    majority-vote label and its mean confidence across all windows in the
    file -- this is what gets logged to behavior_history. window_labels /
    window_confidences hold the full per-window breakdown for anyone who
    wants the raw timeline (e.g. a future timeline chart on the dashboard,
    mirroring the notebook's per-cow monitoring report)."""

    behavior_label: str
    confidence: float

    architecture: str
    num_windows: int

    window_labels: list = field(default_factory=list)
    window_confidences: np.ndarray = None

    behavior_distribution: dict = field(default_factory=dict)  # label -> window count

    inference_time: float = 0.0

    # Grad-CAM explanation for ONE representative window (the first window
    # whose prediction matches the majority-vote label -- see pipeline.py),
    # not all of them: running Grad-CAM on every window in a file that can
    # hold dozens of windows would be slow for little extra insight, since
    # windows sharing the majority label tend to attend to similar
    # temporal patterns. None if num_windows == 0.
    gradcam: np.ndarray | None = None
    representative_signal: np.ndarray | None = None  # (SEQ_LEN, 4) raw window, matches gradcam
    representative_window_index: int | None = None  # index into window_labels/window_confidences
