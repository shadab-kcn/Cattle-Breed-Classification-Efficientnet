import os
import torch

ROOT_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        ".."
    )
)

# =========================================================
# DATA SETTINGS
# =========================================================

SEQ_LEN = 256

FEATURE_NAMES = [
    "Time",

    "Acceleration_X",
    "Acceleration_Y",
    "Acceleration_Z",

    "Gravity_X",
    "Gravity_Y",
    "Gravity_Z",

    "Gyroscope_X",
    "Gyroscope_Y",
    "Gyroscope_Z",

    "Roll",
    "Pitch",
    "Yaw"
]

NUM_FEATURES = len(FEATURE_NAMES)

# =========================================================
# MODEL SETTINGS
# =========================================================

INPUT_DIM = 256   # CNN-LSTM embedding size

CLASS_LABELS = {
    0: "Healthy",
    1: "Mild Lameness",
    2: "Moderate Lameness",
    3: "Severe Lameness",
    4: "Critical Lameness"
}

NUM_CLASSES = len(CLASS_LABELS)

# =========================================================
# MODEL PATHS
# =========================================================

GAIT_MODEL_PATH = os.path.join(
    ROOT_DIR,
    "models",
    "gait_lameness",
    "best_cnn_lstm_gait.pth"
)

LAMENESS_MODEL_PATH = os.path.join(
    ROOT_DIR,
    "models",
    "gait_lameness",
    "best_mlp_lame.pth"
)

BACKGROUND_EMBEDDINGS_PATH = os.path.join(
    ROOT_DIR,
    "models",
    "gait_lameness",
    "background_embeddings.npy"
)

BREED_MODEL_PATH = os.path.join(
    ROOT_DIR,
    "models",
    "breed_classifier",
    "best_efficientnet_b0.pth"
)

# =========================================================
# FACIAL RECOGNITION SETTINGS
# =========================================================

# Backbone architecture the identification checkpoint was trained with in
# train_cow_identification_multiseed.ipynb. Update this to whichever
# architecture actually won the multi-seed comparison (agg_df.iloc[0]) --
# it must match the checkpoint at FACE_ID_MODEL_PATH exactly, since the
# classifier head is stripped off and the backbone is reused as a feature
# extractor.
FACE_ID_ARCH = "resnet50"

FACE_ID_IMG_SIZE = 224

FACE_ID_MODEL_PATH = os.path.join(
    ROOT_DIR,
    "models",
    "facial_recognition",
    "best_identification_model.pt"
)

# Cosine similarity (0-1) an enrolled cow's gallery embedding must clear for
# a query image to be accepted as a match, rather than reported as unknown.
# This is a starting value, not a tuned one -- see the note in
# src/facial_recognition/identity_predict.py for how to calibrate it.
FACE_ID_SIMILARITY_THRESHOLD = 0.6

# =========================================================
# BREED CLASSIFICATION SETTINGS
# =========================================================

# Below this confidence (%), the breed classifier's raw argmax prediction
# is not trustworthy enough to record as fact -- FacialRecognitionPipeline
# stores "Unclassified" instead (see _get_breed()). The actual confidence
# is still returned/logged alongside it either way, so nothing is hidden,
# just not asserted as a definite breed. Chosen as a reasonable starting
# gate, not a calibrated value -- revisit if you see it firing too often
# or too rarely against real enrollment photos.
BREED_CONFIDENCE_THRESHOLD = 60.0

# =========================================================
# BEHAVIOR MONITORING SETTINGS
# =========================================================
# Ported from Behaviour_Recognition_MmCows (mmcows_cnn_*.py). CNN+GRU was
# the winning architecture of the three compared (cnn_lstm, cnn_gru,
# cnn_transformer), and it's the only one with a trained checkpoint
# (models/behavior_monitoring/best_model.pth) -- so it's the default and
# the only one that will actually load. The other two architecture
# classes are still defined in src/behavior_monitoring/model.py so that
# dropping in best_cnn_lstm.pth / best_cnn_transformer.pth later (using
# the filenames in BEHAVIOR_MODEL_FILENAMES below) is a config-only change.
DEFAULT_BEHAVIOR_ARCHITECTURE = "cnn_gru"

# Sequence window: each prediction consumes a (SEQ_LEN, NUM_FEATURES) window
# of IMU-derived signal -- 256 timesteps x 4 channels (Acc, EMA_Acc,
# Acc_Jerk_Mag, Head_Angle per the mmcows preprocessing), matching the
# .npz "X" arrays produced by mmcows_split_train_val_test.py.
BEHAVIOR_SEQ_LEN = 256
BEHAVIOR_NUM_FEATURES = 4

# Channel order matches the mmcows preprocessing referenced above and the
# order BEHAVIOR_NORM_MEAN/STD below are given in. Used only for labeling
# the Grad-CAM signal-overlay plot -- has no effect on the model itself.
BEHAVIOR_FEATURE_NAMES = [
    "Acceleration Magnitude",
    "EMA Acceleration",
    "Acceleration Jerk Magnitude",
    "Head Angle",
]

BEHAVIOR_MODEL_CONFIG = {
    "hidden_size": 128,
    "num_layers": 2,
    "dropout": 0.3,
    "num_classes": 7,
    "nhead": 4,               # cnn_transformer only
    "dim_feedforward": 256,   # cnn_transformer only
}

BEHAVIOR_CLASS_LABELS = {
    0: "Walking",
    1: "Standing",
    2: "Feeding Head Up",
    3: "Feeding Head Down",
    4: "Licking",
    5: "Drinking",
    6: "Lying",
}

# Fixed TRAIN-split normalization stats from
# Behaviour_Processed/reports/normalization.json. Every window must be
# normalized with THESE values (not re-derived per-sample) to match what
# the model was trained on.
BEHAVIOR_NORM_MEAN = [
    -6.124297142028809,
    -1.5079840421676636,
    -6.199285984039307,
    23.397165298461914,
]
BEHAVIOR_NORM_STD = [
    2.218945264816284,
    3.411487340927124,
    2.014711856842041,
    14.837876319885254,
]

BEHAVIOR_MODEL_DIR = os.path.join(ROOT_DIR, "models", "behavior_monitoring")

# Maps the architecture keys used by the Cow Dashboard selectbox to the
# checkpoint filename expected for each. Only "cnn_gru" -> best_model.pth
# actually exists right now; the other two will raise FileNotFoundError
# until a matching checkpoint is dropped into BEHAVIOR_MODEL_DIR under
# these names.
BEHAVIOR_MODEL_FILENAMES = {
    "cnn_lstm": "best_cnn_lstm.pth",
    "cnn_gru": "best_model.pth",
    "transformer": "best_cnn_transformer.pth",
}

# =========================================================
# DATABASE SETTINGS
# =========================================================

DB_PATH = os.path.join(
    ROOT_DIR,
    "database",
    "cattle_records.db"
)

# =========================================================
# DEVICE
# =========================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"