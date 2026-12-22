# Database + Facial Recognition patch

Unzip this into your project root (it only adds/overwrites the files listed
below — everything else in your project is untouched).

## New files

- `src/database/__init__.py`, `src/database/records_db.py`
  SQLite-backed store for cow profiles, face embedding gallery, and
  gait/behavior history. DB file lives at `database/cattle_records.db`
  (created automatically on first run).

- `src/facial_recognition/__init__.py`
- `src/facial_recognition/model.py`
  Loads your trained closed-set identification checkpoint and strips the
  final classification layer, turning it into an embedding extractor.
  **You need to point this at your actual checkpoint** — see "Action
  required" below.
- `src/facial_recognition/identity_predict.py`
  Image -> embedding inference, plus notes on calibrating the similarity
  threshold once you have a populated gallery.
- `src/facial_recognition/pipeline.py`
  `FacialRecognitionPipeline` with `.identify()` and `.enroll()`, matching
  exactly what `app/pages/Facial Recognition.py` already calls. Breed is
  looked up via your existing `breed_classification` module and attached
  as metadata (never used to decide identity).
- `src/facial_recognition/prediction_result.py`
  `IdentifyResult` / `EnrollResult` dataclasses.

## Modified files

- `src/config/settings.py`
  Added: `FACE_ID_ARCH`, `FACE_ID_IMG_SIZE`, `FACE_ID_MODEL_PATH`,
  `FACE_ID_SIMILARITY_THRESHOLD`, `DEFAULT_BEHAVIOR_ARCHITECTURE`
  (placeholder — behavior_monitoring module isn't built yet), `DB_PATH`.
  Everything that existed before is unchanged.

- `src/gait_lameness/pipeline.py`
  `GaitLamenessPipeline.predict()` now takes an optional `cow_id` param.
  When provided, the reading is logged to `gait_history` via
  `records_db.log_gait_reading()` so it shows up on the Cow Dashboard's
  trend chart. `cow_id=None` (default) behaves exactly as before —
  `run_pipeline.py` needs no changes.

## Action required before running

1. **Copy your trained identification checkpoint** to
   `models/facial_recognition/best_identification_model.pth` (matching
   `FACE_ID_MODEL_PATH` in settings.py) — use the best-scoring checkpoint
   from `train_cow_identification_multiseed.ipynb`'s `best_run["checkpoint"]`.
2. **Set `FACE_ID_ARCH`** in `src/config/settings.py` to whatever
   architecture actually won that comparison (`agg_df.iloc[0]["model"]` in
   the notebook) — it must match the checkpoint exactly, or loading will
   fail with a shape-mismatch error that tells you as much.
3. Run the app — `records_db.init_db()` runs automatically the first time
   `FacialRecognitionPipeline` is constructed, so no manual DB setup step
   is needed.

## Known limitation, worth documenting in the paper either way

The identification model was trained closed-set (fixed N cows, softmax
head). This patch reuses its backbone as an embedding extractor for
open-set identify/enroll rather than retraining with a metric-learning
objective (triplet loss / ArcFace) — full design rationale is in the
docstring at the top of `src/facial_recognition/model.py`. This is a
reasonable v1 (and arguably a defensible research framing: "demonstrates
the identify+enroll loop is feasible, full metric-learning re-training is
future work"), but calibrate `FACE_ID_SIMILARITY_THRESHOLD` against real
enrolled cows before trusting it, using the procedure noted in
`identity_predict.py`.

## Not done yet

`app/pages/Cow Dashboard.py` also imports `src.behavior_monitoring.pipeline`,
which doesn't exist yet — that page will still fail to load until that
module is built (next planned step). `app/pages/Facial Recognition.py`
should work now.
