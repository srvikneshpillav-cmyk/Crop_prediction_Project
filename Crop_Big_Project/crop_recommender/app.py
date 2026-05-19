import logging

from flask import Flask, jsonify, render_template, request

from .config import PROJECT_ROOT, AppConfig
from .features import TEMPLATE_FEATURES
from .model import CropModelService
from .presets import FIELD_PRESETS
from .validation import parse_crop_inputs


def create_app(config: AppConfig | None = None) -> Flask:
    config = config or AppConfig.from_env()
    app = Flask(
        __name__,
        template_folder=str(PROJECT_ROOT / "templates"),
        static_folder=str(PROJECT_ROOT / "static"),
    )
    app.config.from_mapping(
        DEBUG=config.debug,
        TESTING=config.testing,
        JSON_SORT_KEYS=False,
    )

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )

    model_service = CropModelService(
        data_path=config.data_path,
        estimator_count=config.estimator_count,
        random_state=config.random_state,
    )
    app.extensions["crop_model_service"] = model_service
    app.extensions["top_prediction_count"] = config.top_prediction_count

    @app.after_request
    def add_security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response

    @app.get("/")
    def home():
        return render_template(
            "index.html",
            features=TEMPLATE_FEATURES,
            values={},
            errors=[],
            presets=FIELD_PRESETS,
            report=model_service.report,
        )

    @app.post("/predict")
    def predict():
        values, errors = parse_crop_inputs(request.form)

        if errors:
            return render_template(
                "index.html",
                features=TEMPLATE_FEATURES,
                values=values,
                errors=errors,
                presets=FIELD_PRESETS,
                report=model_service.report,
            ), 400

        prediction = model_service.predict(
            values,
            top_count=app.extensions["top_prediction_count"],
        )

        return render_template(
            "result.html",
            crop=prediction.crop,
            confidence=prediction.confidence,
            suitability=prediction.suitability,
            accuracy=model_service.report.accuracy,
            sample_count=model_service.report.sample_count,
            top_crops=prediction.alternatives,
            guidance=prediction.guidance,
            insights=prediction.insights,
            drivers=prediction.drivers,
            correction_plan=prediction.correction_plan,
        )

    @app.post("/api/predict")
    def api_predict():
        payload = request.get_json(silent=True) or {}
        values, errors = parse_crop_inputs(payload)

        if errors:
            return jsonify({"errors": errors}), 400

        prediction = model_service.predict(
            values,
            top_count=app.extensions["top_prediction_count"],
        )
        return jsonify(
            {
                "crop": prediction.crop,
                "confidence": prediction.confidence,
                "suitability": prediction.suitability,
                "alternatives": [
                    {"crop": crop, "confidence": confidence}
                    for crop, confidence in prediction.alternatives
                ],
                "guidance": prediction.guidance,
                "insights": [
                    {
                        "name": insight.name,
                        "label": insight.label,
                        "value": insight.value,
                        "typical": insight.typical,
                        "range": [insight.minimum, insight.maximum],
                        "status": insight.status,
                        "message": insight.message,
                    }
                    for insight in prediction.insights
                ],
                "drivers": [
                    {"label": driver.label, "importance": driver.importance}
                    for driver in prediction.drivers
                ],
                "correction_plan": [
                    {
                        "label": step.label,
                        "status": step.status,
                        "current": step.current,
                        "target": step.target,
                        "action": step.action,
                    }
                    for step in prediction.correction_plan
                ],
                "model": {
                    "accuracy": model_service.report.accuracy,
                    "sample_count": model_service.report.sample_count,
                    "crop_count": model_service.report.crop_count,
                },
            }
        )

    @app.get("/health")
    def health():
        return jsonify(
            {
                "status": "ok",
                "model_loaded": True,
                "sample_count": model_service.report.sample_count,
                "crop_count": model_service.report.crop_count,
            }
        )

    @app.errorhandler(404)
    def not_found(error):
        if request.path.startswith("/api/") or request.path == "/health":
            return jsonify({"error": "Not found"}), 404
        return render_template(
            "index.html",
            features=TEMPLATE_FEATURES,
            values={},
            errors=["The requested page was not found."],
            presets=FIELD_PRESETS,
            report=model_service.report,
        ), 404

    @app.errorhandler(500)
    def internal_error(error):
        app.logger.exception("Unhandled application error: %s", error)
        if request.path.startswith("/api/") or request.path == "/health":
            return jsonify({"error": "Internal server error"}), 500
        return render_template(
            "index.html",
            features=TEMPLATE_FEATURES,
            values={},
            errors=["Something went wrong. Please try again."],
            presets=FIELD_PRESETS,
            report=model_service.report,
        ), 500

    return app
