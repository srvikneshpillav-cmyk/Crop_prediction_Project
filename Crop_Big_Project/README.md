# Crop Recommendation System

A Flask application that recommends a crop from soil nutrients and climate conditions using a Random Forest classifier.

## What Is Improved

- App factory pattern for production imports and tests.
- Separate modules for configuration, feature definitions, validation, and model logic.
- HTML form and JSON API prediction endpoints.
- Health endpoint for deployment checks.
- Environment-driven settings.
- Unit and route tests.
- Production server dependencies for Windows and Linux.
- Explainable recommendations with feature-level field intelligence.
- Crop-specific action plans for water, soil, and monitoring.
- Interactive scenario presets for faster demos and exploration.

## Project Structure

```text
crop_recommender/
  app.py          Flask app factory and routes
  config.py       Environment-aware app settings
  features.py     Input feature definitions
  model.py        Dataset loading, training, evaluation, prediction
  validation.py   Request/input validation
templates/
  index.html      Web form
  result.html     Prediction result
tests/            Pytest test suite
app.py            Local development entry point
wsgi.py           Production WSGI entry point
crop_data.csv     Training data
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

For development checks:

```bash
pip install -r requirements-dev.txt
```

## Run For Development

```bash
python app.py
```

Open `http://127.0.0.1:5000`.

## Run For Production

On Windows:

```bash
python -m waitress --listen=0.0.0.0:8000 wsgi:app
```

On Linux:

```bash
gunicorn --bind 0.0.0.0:8000 wsgi:app
```

With Docker:

```bash
docker build -t crop-recommender .
docker run -p 8000:8000 crop-recommender
```

## API

Health check:

```bash
curl http://127.0.0.1:5000/health
```

Prediction:

```bash
curl -X POST http://127.0.0.1:5000/api/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"N\":90,\"P\":42,\"K\":43,\"temperature\":20,\"humidity\":82,\"ph\":6.5,\"rainfall\":200}"
```

The prediction response includes the recommended crop, confidence score, alternatives,
field-level insights, model decision drivers, and crop guidance.

## Test

```bash
pytest
```

## Quality Gates

```bash
ruff check .
pytest -q
```

## Dataset

The CSV must include these columns:

```text
N,P,K,temperature,humidity,ph,rainfall,crop
```

The current sample dataset is intentionally small. For a truly industrial model, replace it with a larger, representative, versioned dataset and track model metrics over time.
