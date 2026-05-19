from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .advisory import guidance_for
from .features import FEATURE_NAMES, FEATURES


@dataclass(frozen=True)
class FeatureInsight:
    name: str
    label: str
    value: float
    typical: float
    minimum: float
    maximum: float
    status: str
    message: str


@dataclass(frozen=True)
class ModelDriver:
    label: str
    importance: float


@dataclass(frozen=True)
class CorrectionStep:
    label: str
    status: str
    current: float
    target: float
    action: str


@dataclass(frozen=True)
class Prediction:
    crop: str
    confidence: float
    suitability: float
    alternatives: list[tuple[str, float]]
    guidance: dict[str, str]
    insights: list[FeatureInsight]
    drivers: list[ModelDriver]
    correction_plan: list[CorrectionStep]


@dataclass(frozen=True)
class ModelReport:
    accuracy: float
    sample_count: int
    crop_count: int
    crops: list[str]


class CropModelService:
    def __init__(self, data_path: Path, estimator_count: int = 200, random_state: int = 42):
        self.data_path = data_path
        self.estimator_count = estimator_count
        self.random_state = random_state
        self.data = self._load_dataset(data_path)
        self.model = self._build_model()
        self.report = self._build_report()
        self._fit()

    def predict(self, values: dict[str, float], top_count: int = 3) -> Prediction:
        input_data = pd.DataFrame([values], columns=FEATURE_NAMES)
        predicted_crop = str(self.model.predict(input_data)[0])
        probabilities = self.model.predict_proba(input_data)[0]
        ranked = sorted(
            zip(self.model.classes_, probabilities, strict=True),
            key=lambda item: item[1],
            reverse=True,
        )[:top_count]

        alternatives = [
            (str(crop).title(), round(float(score) * 100, 1))
            for crop, score in ranked
        ]
        confidence = next(
            (score for crop, score in alternatives if crop == predicted_crop.title()),
            0.0,
        )

        insights = self._feature_insights(predicted_crop, values)

        return Prediction(
            crop=predicted_crop.title(),
            confidence=confidence,
            suitability=self._suitability_score(insights),
            alternatives=alternatives,
            guidance=guidance_for(predicted_crop.title()),
            insights=insights,
            drivers=self._model_drivers(),
            correction_plan=self._correction_plan(insights),
        )

    def _load_dataset(self, data_path: Path) -> pd.DataFrame:
        if not data_path.exists():
            raise FileNotFoundError(f"Dataset not found: {data_path}")

        data = pd.read_csv(data_path).dropna(how="all")
        required_columns = FEATURE_NAMES + ["crop"]
        missing_columns = set(required_columns) - set(data.columns)

        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"Dataset is missing required columns: {missing}")

        data = data[required_columns].dropna()
        data["crop"] = data["crop"].astype(str).str.strip().str.lower()

        if data.empty:
            raise ValueError("Dataset does not contain any usable rows.")

        return data

    def _build_model(self) -> Pipeline:
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "rf",
                    RandomForestClassifier(
                        n_estimators=self.estimator_count,
                        random_state=self.random_state,
                    ),
                ),
            ]
        )

    def _build_report(self) -> ModelReport:
        x = self.data[FEATURE_NAMES]
        y = self.data["crop"]
        accuracy = self._estimate_accuracy(x, y)

        return ModelReport(
            accuracy=round(accuracy, 2),
            sample_count=len(self.data),
            crop_count=int(y.nunique()),
            crops=sorted(crop.title() for crop in y.unique()),
        )

    def _estimate_accuracy(self, x: pd.DataFrame, y: pd.Series) -> float:
        smallest_class_size = int(y.value_counts().min())
        evaluation_model = self._build_model()

        if smallest_class_size >= 2:
            folds = min(3, smallest_class_size)
            cv = StratifiedKFold(
                n_splits=folds,
                shuffle=True,
                random_state=self.random_state,
            )
            return float(cross_val_score(evaluation_model, x, y, cv=cv).mean() * 100)

        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=0.2,
            random_state=self.random_state,
        )
        evaluation_model.fit(x_train, y_train)
        return float(accuracy_score(y_test, evaluation_model.predict(x_test)) * 100)

    def _fit(self) -> None:
        self.model.fit(self.data[FEATURE_NAMES], self.data["crop"])

    def _feature_insights(
        self,
        predicted_crop: str,
        values: dict[str, float],
    ) -> list[FeatureInsight]:
        crop_rows = self.data[self.data["crop"] == predicted_crop]
        insights = []

        for feature in FEATURES:
            series = crop_rows[feature.name]
            typical = float(series.mean())
            minimum = float(series.min())
            maximum = float(series.max())
            value = float(values[feature.name])

            if value < minimum:
                status = "low"
                message = f"Below observed {predicted_crop.title()} range"
            elif value > maximum:
                status = "high"
                message = f"Above observed {predicted_crop.title()} range"
            else:
                status = "optimal"
                message = f"Inside observed {predicted_crop.title()} range"

            insights.append(
                FeatureInsight(
                    name=feature.name,
                    label=feature.label,
                    value=round(value, 2),
                    typical=round(typical, 2),
                    minimum=round(minimum, 2),
                    maximum=round(maximum, 2),
                    status=status,
                    message=message,
                )
            )

        return insights

    def _model_drivers(self, limit: int = 4) -> list[ModelDriver]:
        forest = self.model.named_steps["rf"]
        ranked = sorted(
            zip(FEATURES, forest.feature_importances_, strict=True),
            key=lambda item: item[1],
            reverse=True,
        )[:limit]

        return [
            ModelDriver(label=feature.label, importance=round(float(score) * 100, 1))
            for feature, score in ranked
        ]

    def _suitability_score(self, insights: list[FeatureInsight]) -> float:
        optimal_count = sum(1 for insight in insights if insight.status == "optimal")
        return round((optimal_count / len(insights)) * 100, 1)

    def _correction_plan(self, insights: list[FeatureInsight]) -> list[CorrectionStep]:
        plan = []

        for insight in insights:
            if insight.status == "optimal":
                continue

            if insight.status == "low":
                target = insight.minimum
                action = f"Increase {insight.label} toward at least {target:g}."
            else:
                target = insight.maximum
                action = f"Reduce {insight.label} toward {target:g} or below."

            plan.append(
                CorrectionStep(
                    label=insight.label,
                    status=insight.status,
                    current=insight.value,
                    target=target,
                    action=action,
                )
            )

        return plan
