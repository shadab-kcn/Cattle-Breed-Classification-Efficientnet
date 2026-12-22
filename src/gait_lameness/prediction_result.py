from dataclasses import dataclass
import numpy as np

@dataclass
class PredictionResult:

    gait_label: int
    gait_confidence: float

    lameness_label: str
    lameness_confidence: float

    shap_values: np.ndarray
    explanation: str
    inference_time: float
    input_signal: np.ndarray

    gradcam: np.ndarray | None = None