import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class AppConfig:
    data_path: Path = PROJECT_ROOT / "crop_data.csv"
    debug: bool = False
    testing: bool = False
    random_state: int = 42
    estimator_count: int = 200
    top_prediction_count: int = 3

    @classmethod
    def from_env(cls) -> "AppConfig":
        return cls(
            data_path=Path(os.getenv("CROP_DATA_PATH", PROJECT_ROOT / "crop_data.csv")),
            debug=os.getenv("FLASK_DEBUG", "0") == "1",
            random_state=int(os.getenv("MODEL_RANDOM_STATE", "42")),
            estimator_count=int(os.getenv("MODEL_ESTIMATORS", "200")),
            top_prediction_count=int(os.getenv("TOP_PREDICTION_COUNT", "3")),
        )
