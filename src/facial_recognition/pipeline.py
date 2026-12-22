from src.database import records_db
from src.config.settings import FACE_ID_SIMILARITY_THRESHOLD, FACE_ID_ARCH, BREED_CONFIDENCE_THRESHOLD

from src.facial_recognition.model import load_embedding_model
from src.facial_recognition.identity_predict import embed_image
from src.facial_recognition.gradcam import explain_identity_match
from src.facial_recognition.prediction_result import IdentifyResult, EnrollResult

from src.breed_classification.predict import load_model as load_breed_model, predict_breed


class FacialRecognitionPipeline:
    """Identify a known cow from its face, or enroll a new cow. Breed is
    attached as metadata alongside identity -- it is never used to decide
    who a cow is, only recorded for the profile.

    Grad-CAM (result.gradcam) explains identify() by backpropagating the
    cosine similarity to whichever gallery embedding was the closest match
    -- see facial_recognition/gradcam.py for why that's the right question
    to ask for an open-set embedding model (there's no classifier logit to
    use, unlike breed/gait). It's populated whenever the gallery has at
    least one enrolled cow to compare against, regardless of whether the
    match cleared similarity_threshold -- an explanation for a rejected
    "closest guess" is often exactly what you want to see when debugging a
    false negative.
    """

    def __init__(self, device: str = "cpu", similarity_threshold: float = None):
        self.device = device
        self.similarity_threshold = (
            similarity_threshold if similarity_threshold is not None else FACE_ID_SIMILARITY_THRESHOLD
        )

        records_db.init_db()

        print("Loading facial identification model...")
        self.embedding_model, self.transform, self.embed_dim = load_embedding_model(device)

        self._breed_model_cache = None  # lazy-loaded: (model, class_names, transform)

    # -----------------------------------------------------
    # BREED (metadata only)
    # -----------------------------------------------------

    def _get_breed(self, image_path: str):
        """Best-effort breed lookup. Returns (None, None) if the breed
        checkpoint isn't available yet, rather than failing identification
        over a metadata field.

        Below BREED_CONFIDENCE_THRESHOLD, the raw argmax breed is not
        trustworthy enough to record as fact -- returns "Unclassified"
        instead, with the real confidence still attached, so a low-confidence
        guess never silently becomes a permanent, wrong-looking database
        entry. Confidence is returned either way, gated or not."""
        try:
            if self._breed_model_cache is None:
                self._breed_model_cache = load_breed_model()
            model, class_names, transform = self._breed_model_cache
            breed, confidence = predict_breed(image_path, model, class_names, transform, device=self.device)
            if confidence < BREED_CONFIDENCE_THRESHOLD:
                breed = "Unclassified"
            return breed, confidence
        except FileNotFoundError:
            return None, None

    # -----------------------------------------------------
    # IDENTIFY
    # -----------------------------------------------------

    def identify(self, image_path: str, image_source: str = None) -> IdentifyResult:
        embedding = embed_image(image_path, self.embedding_model, self.transform, self.device)
        cow_id, similarity, matched_embedding = records_db.find_closest_cow_with_embedding(embedding)

        is_known = cow_id is not None and similarity >= self.similarity_threshold
        breed, breed_confidence = self._get_breed(image_path)

        gradcam = None
        if matched_embedding is not None:
            gradcam, _ = explain_identity_match(
                image_path,
                self.embedding_model,
                self.transform,
                FACE_ID_ARCH,
                device=self.device,
                target_embedding=matched_embedding,
            )

        return IdentifyResult(
            is_known=is_known,
            cow_id=cow_id if is_known else None,
            similarity=similarity,
            breed=breed,
            breed_confidence=breed_confidence,
            gradcam=gradcam,
        )

    # -----------------------------------------------------
    # ENROLL
    # -----------------------------------------------------

    def enroll(self, cow_id: str, image_paths: list[str], notes: str = None) -> EnrollResult:
        if records_db.cow_exists(cow_id):
            raise ValueError(f"Cow ID '{cow_id}' already exists.")
        if not image_paths:
            raise ValueError("At least one image is required to enroll a cow.")

        breed, breed_confidence = self._get_breed(image_paths[0])
        records_db.enroll_cow(cow_id, breed=breed, breed_confidence=breed_confidence, notes=notes)

        for path in image_paths:
            embedding = embed_image(path, self.embedding_model, self.transform, self.device)
            records_db.add_face_embedding(cow_id, embedding, image_source=path)

        return EnrollResult(
            cow_id=cow_id,
            num_images_enrolled=len(image_paths),
            breed=breed,
            breed_confidence=breed_confidence,
        )
