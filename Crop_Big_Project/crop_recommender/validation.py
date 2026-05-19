from collections.abc import Mapping

from .features import FEATURES


def parse_crop_inputs(form: Mapping[str, str]) -> tuple[dict[str, float], list[str]]:
    values: dict[str, float] = {}
    errors: list[str] = []

    for feature in FEATURES:
        raw_value = str(form.get(feature.name, "")).strip()

        try:
            value = float(raw_value)
        except ValueError:
            errors.append(f"{feature.label} must be a number.")
            continue

        if value < feature.minimum or value > feature.maximum:
            errors.append(
                f"{feature.label} must be between {feature.minimum:g} and {feature.maximum:g}."
            )

        values[feature.name] = value

    return values, errors
