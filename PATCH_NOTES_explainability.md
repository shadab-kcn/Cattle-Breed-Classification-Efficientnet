# Explainability patch — Grad-CAM for breed, facial recognition, behavior

Extends the same explainability standard your `Gait_Lameness_Explainability.ipynb`
already established (Grad-CAM as primary method, hooking the last conv block
via forward/backward hooks) to the three modules that didn't have it yet.
Gait/lameness itself is untouched — it already had this.

## New files
- `src/breed_classification/gradcam.py` — `explain_breed_gradcam()`. Direct
  production port of `Breed_Classification_Explainability.ipynb`'s Section 2
  (single-checkpoint Grad-CAM): same target-layer choice (`layer4[-1]` for
  ResNets, `features[-1]` for EfficientNets), same hook mechanics.
- `src/facial_recognition/gradcam.py` — `explain_identity_match()`. **No
  notebook template exists for this one** — the identification backbone has
  its classifier head stripped to an embedding extractor (see
  `facial_recognition/model.py`'s docstring), so there's no logit to
  backprop the way standard Grad-CAM does. Fix: backprop the **cosine
  similarity to the matched gallery embedding** instead of a class score.
  That directly answers the question identify() actually asks — "why did
  the model think this image matches cow X?" — rather than a proxy
  question about class membership that doesn't apply to an open-set
  embedding model. Falls back to explaining embedding-norm saliency if
  there's no gallery match to compare against (empty gallery) — noted in
  the docstring as a debugging fallback, not a decision explanation.

## Modified files
- `src/explainability/gradcam_utils.py`
  Added `GradCAM2D` (image-CNN Grad-CAM, generalizes the existing
  `GradCAM1D` pattern) and `unnormalize_image()`. `GradCAM2D.generate()`
  accepts an optional `score_fn` so the facial-recognition module can
  backprop cosine similarity instead of a logit — everything else
  (breed classifier) uses the default argmax-logit behavior.
- `src/explainability/xai_visualization.py`
  - `overlay_gradcam_on_signals()` now takes an optional `feature_names`
    param (defaults to the existing gait `FEATURE_NAMES`, so no existing
    caller changes) — needed because behavior monitoring has 4 channels,
    not gait's 13.
  - Fixed a real bug in `plot_gradcam_image()`: it always divided the
    input image by 255, assuming raw 0–255 input, but the natural input
    (an unnormalized tensor from `unnormalize_image()`) is already in
    [0, 1] — was silently producing a near-black image under the heatmap.
    Also fixed cv2's heatmap coming out BGR while the image is RGB (colors
    were swapped in the overlay). Detects scale automatically now; no
    caller changes needed since this function had no existing callers.
- `src/breed_classification/model.py`
  Added `get_target_layer(model, arch)`, mirroring the explainability
  notebook's `grad_cam_target_layer()`.
- `src/breed_classification/predict.py`
  `load_model()` now stashes `model.arch`, `model.norm_mean`,
  `model.norm_std` as plain attributes on the returned model (harmless —
  `nn.Module` only intercepts `Parameter`/`Module`/`Tensor` assignment).
  Lets `gradcam.py` resolve the right target layer and denormalization
  stats without needing the raw checkpoint dict passed around separately.
  `predict_breed()` itself is unchanged.
- `src/facial_recognition/model.py`
  Added `get_target_layer(model, arch)` (ResNet/EfficientNet/MobileNetV3
  variants — matches `FACE_ID_ARCH`'s allowed values). Valid to call after
  `_strip_head()` since head-stripping only touches the final linear
  layer, not the conv backbone.
- `src/facial_recognition/pipeline.py`
  `identify()` now populates `IdentifyResult.gradcam` whenever the gallery
  has at least one enrolled cow to compare against — **regardless of
  whether the match cleared `similarity_threshold`**, since an
  explanation for a rejected "closest guess" is often exactly what you
  want when debugging a false negative. Uses the new
  `records_db.find_closest_cow_with_embedding()` to get the actual matched
  vector (not just the similarity score) to backprop against.
- `src/facial_recognition/prediction_result.py`
  Updated the stale `IdentifyResult.gradcam` comment (was "not populated
  yet").
- `src/database/records_db.py`
  Added `find_closest_cow_with_embedding()` — same nearest-neighbor logic
  as the existing `find_closest_cow()`, but also returns the matched
  embedding vector itself. `find_closest_cow()` is untouched; existing
  callers unaffected.
- `src/behavior_monitoring/pipeline.py`
  `BehaviorMonitoringPipeline` now builds a `GradCAM1D` on
  `self.model.cnn[-1]` at init (same hook-point convention as
  `GaitLamenessPipeline`'s `self.gait_model.conv[-1]` — works for all
  three architectures in `model.py` since they share the same CNN front
  end). `predict()` explains **one representative window**, not all of
  them: specifically the first window whose prediction matches the
  logged majority-vote label — running Grad-CAM on every window in a
  file that can hold dozens would be slow for little extra insight.
- `src/behavior_monitoring/prediction_result.py`
  Added `gradcam`, `representative_signal`, `representative_window_index`
  fields to `BehaviorResult`.
- `src/config/settings.py`
  Added `BEHAVIOR_FEATURE_NAMES` (4 channel labels, for the Grad-CAM
  signal-overlay plot only — no effect on the model).
- `app/pages/Breed Classifier.py`
  Now calls `explain_breed_gradcam()` instead of `predict_breed()` and
  shows the Grad-CAM heatmap under the prediction via
  `plot_gradcam_image()`.
- `app/pages/Cow Dashboard.py`
  Behavior-reading expander now stashes the Grad-CAM result in
  `st.session_state` (needed because the existing `st.rerun()` right
  after logging would otherwise wipe out any plot drawn before it) and
  displays it in a new section right below the expander, using
  `overlay_gradcam_on_signals()` with the new `BEHAVIOR_FEATURE_NAMES`.
- `app/pages/Facial Recognition.py`
  **Not modified.** It already had the display code waiting for
  `result.gradcam` (`if result.gradcam is not None: ax.imshow(...)`) —
  only `pipeline.py` needed to actually populate the field.

## Also re-applied: breed-confidence gating (from the previous session)

The uploaded `project.zip` didn't actually have this yet, despite the
transcript describing it as done — re-applied it here:

- `src/config/settings.py`: added `BREED_CONFIDENCE_THRESHOLD = 60.0`.
- `src/facial_recognition/pipeline.py`: `_get_breed()` now returns
  `"Unclassified"` instead of the raw argmax breed when confidence is
  below the threshold. The real confidence is still returned/logged
  either way — nothing is hidden, just not asserted as a definite breed.

**Database migration**: checked `database/cattle_records.db` against the
new threshold and found **two** bootstrap-enrolled records below 60%, not
just the one the previous session flagged — `cow_004` (59.78%, already
known) and `cow_011` (52.09%, not previously caught). Updated both rows'
`breed` to `"Unclassified"`, `breed_confidence` left untouched as the real
recorded value. This is a one-time data fix; the code gate only applies
going forward to new enrollments/identifications.

## Design note: why Grad-CAM only, no SHAP, for these three
`Breed_Classification_Explainability.ipynb` states this explicitly: for
image CNNs, Grad-CAM is the appropriate primary method, and SHAP is kept
off by default as an optional, slower cross-check. Behavior monitoring's
architecture (CNN front end -> RNN -> classifier, no separate
embedding-stage classifier) is the same shape as gait's CNN-LSTM half —
SHAP earns its place in gait/lameness specifically because lameness has a
*separate* embedding-to-classifier MLP stage worth explaining on its own
terms. Breed, facial recognition, and behavior monitoring are each one
end-to-end network, so Grad-CAM alone is the right scope, consistent with
your own notebooks' choices.

## Tested
`python -m py_compile` on every new/changed file — all clean.

**Not run**: an actual end-to-end smoke test against the real checkpoints
in this project (the way the breed-threshold fix was verified in the
previous session). This follow-up session's sandbox has no network access
and does not have `torch`/`torchvision`/`opencv`/`shap` installed, so I
could not execute the pipelines here. Every shape/attribute-name
assumption below was checked by reading the actual model source files
(`model.py` for all four modules) rather than executed, and the patterns
mirror code that's already running in your project (`GradCAM1D` on
`gait_model.conv[-1]`, `GradCAM2D` is the same mechanics generalized to
2D). Before you trust this, please run each page once against a real
image/npz and confirm the heatmaps render — if anything breaks, the most
likely failure points are:
- `src/facial_recognition/gradcam.py` — the cosine-similarity `score_fn`
  path is the one genuinely novel piece with no notebook precedent.
- `Cow Dashboard.py`'s `st.session_state` handoff around `st.rerun()`.
