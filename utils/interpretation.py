def get_confidence_color(conf):

    if conf >= 0.8:
        return "green"

    elif conf >= 0.5:
        return "orange"

    return "red"


def get_severity_color(label):

    colors = {
        0: "green",
        1: "yellow",
        2: "orange",
        3: "red",
        4: "darkred"
    }

    return colors.get(label, "gray")


def generate_interpretation(
    label,
    confidence,
    top_features
):

    return f"""
    The model predicts gait severity level:
    {label}

    Confidence:
    {confidence*100:.2f}%

    Most influential sensor signals:
    {", ".join(top_features)}
    """