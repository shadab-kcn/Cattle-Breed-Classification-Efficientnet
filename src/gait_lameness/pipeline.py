import numpy as np
import torch
import time


from src.explainability.gradcam_utils import GradCAM1D
from src.gait_lameness.prediction_result import PredictionResult
from utils.system_utils import (
    logger,
    Timer,
    set_seed
)

from src.gait_lameness.gait_predict import (
    load_gait_model,
    predict_gait
)

from src.gait_lameness.lameness_predict import (
    load_lameness_model,
    predict_lameness
)

from src.explainability.shap_utils import run_shap_on_embedding

from src.config.settings import CLASS_LABELS
from src.database import records_db


class GaitLamenessPipeline:

    def __init__(self, device="cpu"):

        self.device = device

        set_seed(42)
        print("Loading gait model...")
        self.gait_model = load_gait_model(device)

        print("Loading lameness model...")
        self.lameness_model = load_lameness_model(device)

        self.gradcam = GradCAM1D(
        self.gait_model,
        self.gait_model.conv[-1]   # AdaptiveAvgPool1d layer
        )

    def predict(self, npz_path, cow_id=None):
        """If cow_id is given, the reading is also logged to the per-cow
        gait_history table (records_db.log_gait_reading) so it shows up on
        the Cow Dashboard's trend chart. Pass cow_id=None (default) for a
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

        # Take first sample
        X = X[0]

        # =====================================================
        # NORMALIZATION
        # =====================================================

        mean = X.mean(axis=0)
        std = X.std(axis=0) + 1e-8

        X = (X - mean) / std

        # =====================================================
        # TENSOR
        # =====================================================

        tensor = torch.tensor(
            X,
            dtype=torch.float32
        ).unsqueeze(0).to(self.device)

        print("Final input shape:", tensor.shape)

        # =====================================================
        # GAIT PREDICTION
        # =====================================================

        gait_pred, gait_conf = predict_gait(
            tensor,
            self.gait_model,
            self.device
        )

        # =====================================================
        # GRAD-CAM
        # =====================================================

        cam = self.gradcam.generate(tensor)

        # =====================================================
        # EMBEDDING EXTRACTION
        # =====================================================

        with torch.no_grad():

            embedding = self.gait_model(
                tensor,
                return_embedding=True
            )

        embedding = embedding.squeeze(0)

        # =====================================================
        # LAMENESS PREDICTION
        # =====================================================

        lameness_pred, lameness_conf = predict_lameness(
            embedding,
            self.lameness_model,
            self.device
        )

        # =====================================================
        # SHAP ON LATENT EMBEDDING
        # =====================================================

        shap_values = run_shap_on_embedding(
            self.lameness_model,
            embedding,
            device=self.device
        )

        print("SHAP shape:", shap_values.shape)
        print("SHAP min :", np.min(shap_values))
        print("SHAP max :", np.max(shap_values))
        print("SHAP std :", np.std(shap_values))

        # =====================================================
        # FEATURE IMPORTANCE
        # =====================================================
        explanation_text = f"""
        Prediction: {CLASS_LABELS[lameness_pred]}

        Confidence: {lameness_conf * 100:.2f}%

        This prediction is based on the learned latent gait representation extracted by the CNN-LSTM feature extractor.

        SHAP analysis was performed on the latent embedding used by the lameness classifier, providing an explanation of the model's internal decision process.
        """
        inference_time = time.perf_counter() - start_time

        logger.info(
            f"Lameness={CLASS_LABELS[lameness_pred]} | "
            f"Confidence={lameness_conf:.3f} | "
            f"Inference={inference_time:.3f}s"
        )

        # =====================================================
        # LOG TO PER-COW HISTORY (only if this reading is attached to a cow)
        # =====================================================

        if cow_id is not None:
            records_db.log_gait_reading(
                cow_id=cow_id,
                lameness_label=CLASS_LABELS[lameness_pred],
                lameness_confidence=lameness_conf,
                gait_label=gait_pred,
                gait_confidence=gait_conf,
                source_file=npz_path,
            )

        # =====================================================
        # RETURN
        # =====================================================

        return PredictionResult(
            gait_label=gait_pred,
            gait_confidence=gait_conf,

            lameness_label=CLASS_LABELS[lameness_pred],
            lameness_confidence=lameness_conf,

            shap_values=shap_values,
            explanation=explanation_text,
            inference_time=inference_time,

            input_signal=X,

            gradcam=cam
        )