import numpy as np


def generate_reasoning(
    feature_importance,
    feature_names,
    top_k=3
):

    top_idx = np.argsort(
        feature_importance
    )[-top_k:][::-1]

    reasons = []

    for idx in top_idx:

        reasons.append(
            feature_names[idx]
        )

    return reasons


def format_prediction_output(
    label,
    confidence,
    reasons
):

    confidence_pct = confidence * 100

    text = f"""
Prediction: {label}

Confidence: {confidence_pct:.2f}%

Key contributing features:
- {chr(10).join(reasons)}

The detected movement patterns indicate possible gait irregularities associated with lameness severity.
"""

    return text