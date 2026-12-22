# Behavior Monitoring Patch

Ports `mmcows_cnn_gru.py` (the winning architecture per your comparison,
confirmed as CNN+GRU) into `src/behavior_monitoring/`, completing the last
blocker on Cow Dashboard.py.

## New files
- `src/behavior_monitoring/model.py` — `CNNGRU` (matches best_model.pth
  exactly, verified against the checkpoint's own state_dict shapes), plus
  `CNNLSTM` / `CNNTransformer` kept for parity so dropping in
  `best_cnn_lstm.pth` / `best_cnn_transformer.pth` later is config-only.
- `src/behavior_monitoring/behavior_predict.py` — checkpoint loading +
  inference, using the **fixed train-split normalization stats** you
  provided (not per-sample stats — this matters, see below).
- `src/behavior_monitoring/prediction_result.py` — `BehaviorResult`
  dataclass: majority-vote label/confidence across all windows in the
  uploaded file, plus the full per-window breakdown for later use (e.g. a
  timeline chart).
- `src/behavior_monitoring/pipeline.py` — `BehaviorMonitoringPipeline`,
  same shape as `GaitLamenessPipeline`: loads the model once, `predict()`
  optionally logs to `records_db.log_behavior_reading()` when given a
  `cow_id`.

## settings.py changes
1. **Bug fix**: `DEFAULT_BEHAVIOR_ARCHITECTURE` was `"cnn_transformer"`,
   which isn't in the dashboard's `["cnn_lstm", "cnn_gru", "transformer"]`
   list — `.index()` on it raised `ValueError` before the page could even
   render. Now `"cnn_gru"`, matching your confirmation and the only
   architecture with a trained checkpoint.
2. **Bug fix**: `FACE_ID_MODEL_PATH` now points at
   `best_identification_model.pt` (no h), matching the actual file —
   per your instruction, the file wasn't renamed.
3. Added `BEHAVIOR_SEQ_LEN`, `BEHAVIOR_NUM_FEATURES`,
   `BEHAVIOR_MODEL_CONFIG`, `BEHAVIOR_CLASS_LABELS`, `BEHAVIOR_NORM_MEAN` /
   `BEHAVIOR_NORM_STD` (from your `normalization.json`),
   `BEHAVIOR_MODEL_DIR`, `BEHAVIOR_MODEL_FILENAMES`.

## Design note: normalization
`mmcows_cnn_gru.py` normalizes with **fixed training-set mean/std**
(`normalization.json`), unlike `GaitLamenessPipeline`, which recomputes
mean/std per uploaded sample. This patch follows the behavior model's own
training convention — using per-sample stats here would silently mismatch
what the model learned on. Don't copy the gait pipeline's normalization
pattern into this module.

## Design note: one file, many windows
A behavior `.npz` upload typically holds a stretch of consecutive windows
for a cow (not one instant, unlike a single gait reading). `predict()`
runs inference on every window and logs the **majority-vote** behavior as
the single `behavior_history` row, matching what
`Cow Dashboard.py`'s `st.success(f"Logged: {result.behavior_label}...")`
expects. The full per-window labels/confidences are still on the returned
`BehaviorResult` if you want to add a timeline view later — the notebook's
own `T09_monitoring_report.csv` / timeline plot is the template for that.

## Tested
- Loaded the real `models/behavior_monitoring/best_model.pth` into
  `CNNGRU` — state_dict keys match exactly (verified layer-by-layer
  against the checkpoint before writing model.py).
- Ran a synthetic multi-window `.npz` through the full pipeline,
  confirmed majority-vote logic and `records_db.log_behavior_reading()`
  round-trip.
- Confirmed the old `.index(DEFAULT_BEHAVIOR_ARCHITECTURE)` crash is gone
  and `FACE_ID_MODEL_PATH` now resolves to a file that actually exists.
- `py_compile` on every new/changed file plus `Cow Dashboard.py`.

## Still open (only if you want it)
`cnn_lstm` and `transformer` in the dashboard's architecture dropdown will
raise a clean `FileNotFoundError` (already caught by
`Cow Dashboard.py`'s `except FileNotFoundError`) until you train and drop
in `best_cnn_lstm.pth` / `best_cnn_transformer.pth` — no code changes
needed for that, just the checkpoint files.

## Update — one more bug found during full smoke test
While running all four pipelines end-to-end together (not just in
isolation), `FacialRecognitionPipeline` failed to load
`best_identification_model.pt` with a wall of `size mismatch` errors.
`settings.py` had `FACE_ID_ARCH = "resnet18"`, but the checkpoint's own
state_dict is unmistakably a **ResNet50** (bottleneck blocks throughout,
including a downsample on `layer1.0`, and `fc.weight` shaped
`[43, 2048]` — ResNet18 uses basic blocks and a 512-dim `fc`). Fixed to
`FACE_ID_ARCH = "resnet50"` and reconfirmed the checkpoint now loads
cleanly.

After this fix, all four modules (facial recognition, breed
classification, gait/lameness, behavior monitoring) load their real
checkpoints and initialize without error in a single process — this is
the first time the whole `src/` tree has been exercised together, and it
now comes up clean.
