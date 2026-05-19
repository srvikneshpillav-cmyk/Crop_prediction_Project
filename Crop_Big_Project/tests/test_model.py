from crop_recommender.config import PROJECT_ROOT
from crop_recommender.model import CropModelService


def test_crop_model_service_predicts_known_rice_sample():
    service = CropModelService(PROJECT_ROOT / "crop_data.csv")

    prediction = service.predict(
        {
            "N": 90,
            "P": 42,
            "K": 43,
            "temperature": 20,
            "humidity": 82,
            "ph": 6.5,
            "rainfall": 200,
        }
    )

    assert prediction.crop == "Rice"
    assert prediction.confidence > 0
    assert prediction.suitability == 100.0
    assert len(prediction.alternatives) == 3
    assert prediction.guidance["water"]
    assert len(prediction.insights) == 7
    assert len(prediction.drivers) == 4
    assert prediction.correction_plan == []
    assert {insight.status for insight in prediction.insights} <= {"low", "optimal", "high"}
    assert service.report.sample_count == 15
    assert service.report.crop_count == 5


def test_crop_model_service_creates_correction_plan_for_mismatched_inputs():
    service = CropModelService(PROJECT_ROOT / "crop_data.csv")

    prediction = service.predict(
        {
            "N": 85,
            "P": 40,
            "K": 45,
            "temperature": 22,
            "humidity": 80,
            "ph": 6.7,
            "rainfall": 20,
        }
    )

    assert prediction.suitability < 100
    assert prediction.correction_plan
    assert all(step.action for step in prediction.correction_plan)
