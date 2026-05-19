from dataclasses import dataclass


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    label: str
    minimum: float
    maximum: float
    step: float
    unit: str

    def as_template_context(self) -> dict[str, float | str]:
        return {
            "name": self.name,
            "label": self.label,
            "min": self.minimum,
            "max": self.maximum,
            "step": self.step,
            "unit": self.unit,
        }


FEATURES = [
    FeatureSpec("N", "Nitrogen (N)", 0, 140, 1, "kg/ha"),
    FeatureSpec("P", "Phosphorus (P)", 0, 145, 1, "kg/ha"),
    FeatureSpec("K", "Potassium (K)", 0, 205, 1, "kg/ha"),
    FeatureSpec("temperature", "Temperature", 10, 45, 0.1, "C"),
    FeatureSpec("humidity", "Humidity", 20, 100, 0.1, "%"),
    FeatureSpec("ph", "pH Value", 3.5, 9, 0.1, "pH"),
    FeatureSpec("rainfall", "Rainfall", 20, 300, 0.1, "mm"),
]

FEATURE_NAMES = [feature.name for feature in FEATURES]
TEMPLATE_FEATURES = [feature.as_template_context() for feature in FEATURES]
