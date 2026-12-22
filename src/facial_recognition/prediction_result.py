from dataclasses import dataclass
import numpy as np


@dataclass
class IdentifyResult:
    is_known: bool
    cow_id: str | None
    similarity: float  # cosine similarity, 0-1, against the best-matching gallery embedding

    breed: str | None = None
    breed_confidence: float | None = None  # percentage, 0-100

    # HxW heatmap in [0, 1], explaining similarity to whichever gallery cow
    # was closest (see FacialRecognitionPipeline.identify()). None only
    # when the gallery was empty (nothing to compare against yet).
    gradcam: np.ndarray | None = None


@dataclass
class EnrollResult:
    cow_id: str
    num_images_enrolled: int

    breed: str | None = None
    breed_confidence: float | None = None  # percentage, 0-100
