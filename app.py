"""Local Flask service for individual medical charge estimates."""
import math
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4096
BOUNDS = {"age": (18, 64), "bmi": (15.96, 53.13), "children": (0, 5)}
OPTIONS = {"sex": ("female", "male"), "smoker": ("no", "yes"),
           "region": ("northwest", "northeast", "southwest", "southeast")}
FIELDS = list(BOUNDS) + list(OPTIONS)


def load_model():
    # Load only the trusted local pipeline, once per server process.
    try:
        return joblib.load(Path(__file__).with_name("model.joblib"))
    except Exception:
        app.logger.exception("Could not load model.joblib")
        return None


model = load_model()


def validate(data):
    """Enforce the six-field schema before the encoder sees the input."""
    if not isinstance(data, dict):
        raise ValueError("Send one JSON object with six fields.")
    missing = sorted(set(FIELDS) - data.keys())
    if missing:
        raise ValueError("Missing fields: " + ", ".join(missing))
    if data.keys() - set(FIELDS):
        raise ValueError("Unexpected field. Use only " + ", ".join(FIELDS))
    for key, (low, high) in BOUNDS.items():
        value = data[key]
        # JSON booleans act like integers in Python. Reject them explicitly.
        types = (int, float) if key == "bmi" else (int,)
        if type(value) not in types or not low <= value <= high:
            kind = "a number" if key == "bmi" else "an integer"
            raise ValueError(f"{key} must be {kind} from {low} to {high}.")
    for key, choices in OPTIONS.items():
        if data[key] not in choices:
            raise ValueError(f"{key} must be one of " + ", ".join(choices))


@app.errorhandler(HTTPException)
def http_error(error):
    response = error.get_response()
    response.set_data(app.json.dumps({"error": error.description}))
    response.content_type = "application/json"
    return response


@app.get("/")
def home():
    return render_template("index.html", bounds=BOUNDS, options=OPTIONS)


@app.post("/predict")
def predict():
    if not request.is_json:
        return jsonify(error="Use Content-Type: application/json."), 415
    try:
        data = request.get_json()
    except (ValueError, RecursionError):
        return jsonify(error="Invalid JSON."), 400
    try:
        validate(data)
    except ValueError as error:
        return jsonify(error=str(error)), 400
    if model is None:
        return jsonify(error="Model unavailable. Restore model.joblib and restart."), 503
    try:
        row = pd.DataFrame([data], columns=FIELDS)
        estimate = float(model.predict(row)[0])
        if not math.isfinite(estimate):
            raise ValueError("Nonfinite model output")
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify(error="Prediction failed. Check the model and dependencies."), 500
    return jsonify(predicted_charges=round(estimate, 2))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
