import os

SETTINGS_FILE = "config/settings.py"

FEATURE_NAMES = [
    "Time",
    "Acceleration_X", "Acceleration_Y", "Acceleration_Z",
    "Gravity_X", "Gravity_Y", "Gravity_Z",
    "Gyroscope_X", "Gyroscope_Y", "Gyroscope_Z",
    "Roll", "Pitch", "Yaw"
]

CLASS_LABELS = {
    1: "Healthy",
    2: "Mild Lameness",
    3: "Moderate Lameness",
    4: "Severe Lameness",
    5: "Critical Lameness"
}

with open(SETTINGS_FILE, "r") as f:
    lines = f.readlines()

with open(SETTINGS_FILE, "w") as f:
    for line in lines:
        if line.strip().startswith("FEATURE_NAMES"):
            f.write("FEATURE_NAMES = [\n")
            for name in FEATURE_NAMES:
                f.write(f'    "{name}",\n')
            f.write("]\n\n")
        elif line.strip().startswith("CLASS_LABELS"):
            f.write("CLASS_LABELS = {\n")
            for k, v in CLASS_LABELS.items():
                f.write(f"    {k}: \"{v}\",\n")
            f.write("}\n\n")
        else:
            f.write(line)

print("✅ settings.py updated with meaningful feature names and class labels")