import re


_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"


_POINT_PATTERN = re.compile(
    r"contact\s+point(?:\s+is)?\s*[:=]?\s*\(\s*(%s)\s*,\s*(%s)\s*\)"
    % (_NUMBER, _NUMBER), re.IGNORECASE
)


def _direction(text, name):
    match = re.search(
        name + r"\s+direction(?:\s+is)?\s*[:=]?\s*\[\s*(%s)\s*,\s*(%s)\s*,\s*(%s)\s*\]"
        % (_NUMBER, _NUMBER, _NUMBER), text, re.IGNORECASE,
    )
    if match is None:
        raise ValueError("Missing %s direction" % name)
    return [float(value) for value in match.groups()]


def manipllm_contact(text, image_size=(336, 336)):
    if not isinstance(text, str):
        raise ValueError("Expected a model output string")
    match = re.search(
        r"contact\s+point(?:\s+is)?\s*[:=]?\s*\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)",
        text, re.IGNORECASE,
    )
    if match is None:
        raise ValueError("Missing integer contact point")
    row, column = (int(value) for value in match.groups())
    if not 0 <= row < image_size[0] or not 0 <= column < image_size[1]:
        raise ValueError("Contact point is outside the image")
    return row, column


def validate_manipllm_prediction(text, image_size=(336, 336)):
    manipllm_contact(text, image_size)
    for name in ("gripper\\s+up", "gripper\\s+forward"):
        values = _direction(text, name)
        if any(not value.is_integer() for value in values) or not any(values):
            raise ValueError("Expected nonzero integer %s direction" % name)
    return text


def missed_contact(row, column):
    # A zero segmentation ID has no associated joint to measure.
    return {"contact_pixel": [row, column], "contact_valid": False,
            "failure_source": "no_movable_contact", "succ": False, "mani_succ": False}
