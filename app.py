"""Flask application for the NHAMCS-based educational triage project."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify
from rfv_search import describe, search_codes

BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__)

NUMERIC_FIELDS = {
    "AGE": ("Age (years)", 0, 120, 35, 1),
    "TEMPF": ("Temperature (°F)", 80, 115, 98.6, 1),
    "PULSE": ("Pulse (beats/min)", 0, 300, 85, 1),
    "RESPR": ("Respiratory rate (/min)", 0, 150, 18, 1),
    "BPSYS": ("Systolic BP (mmHg)", 0, 300, 120, 1),
    "BPDIAS": ("Diastolic BP (mmHg)", 0, 200, 80, 1),
    "POPCT": ("Oxygen saturation (%)", 0, 100, 98, 1),
    "PAINSCALE": ("Pain scale", 0, 10, 0, 1),
    "ASTHMA": ("Asthma history", 0, 1, 0, 1),
    "CANCER": ("Cancer history", 0, 1, 0, 1),
    "CEBVD": ("Cerebrovascular disease history", 0, 1, 0, 1),
}
CATEGORICAL_FIELDS = {
    "SEX": ["Male", "Female"],
    "ARREMS": ["1", "2"],
    "EPISODE": ["1", "2"],
    "INJURY": ["0", "1", "2"],
}
RFV_FIELDS = ["RFV1", "RFV2", "RFV3"]
TRIAGE_ORDER = ["Immediate", "Emergent", "Urgent", "Semi-urgent", "Nonurgent"]
TRIAGE_CODE_TO_LABEL = {
    "1": "Immediate",
    "2": "Emergent",
    "3": "Urgent",
    "4": "Semi-urgent",
    "5": "Nonurgent",
}
TRIAGE_LABEL_TO_CODE = {
    label: code for code, label in TRIAGE_CODE_TO_LABEL.items()
}
TRIAGE_CLASS = {
    "Immediate": "critical",
    "Emergent": "high",
    "Urgent": "moderate",
    "Semi-urgent": "low",
    "Nonurgent": "lowest",
}
NUMERIC_FEATURES = ["AGE", "TEMPF", "PULSE", "RESPR", "BPSYS", "BPDIAS", "POPCT",
                    "PAINSCALE", "ASTHMA", "CANCER", "CEBVD"]
CATEGORICAL_FEATURES = ["SEX", "ARREMS", "EPISODE", "INJURY", "RFV1", "RFV2", "RFV3"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

def load_bundle(name):
    path = BASE_DIR / name
    return joblib.load(path) if path.exists() else None

def load_metrics(name):
    path = BASE_DIR / name
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    except (OSError, json.JSONDecodeError):
        return None

def default_values():
    values = {key: config[3] for key, config in NUMERIC_FIELDS.items()}
    values.update({"SEX": "Male", "ARREMS": "2", "EPISODE": "1", "INJURY": "0"})
    values.update({key: "" for key in RFV_FIELDS})
    return values

@app.route("/api/rfv")
def api_rfv():
    """Look up reason-for-visit codes by symptom text."""
    query = request.args.get("q", "").strip()
    results = search_codes(query, limit=None if not query else 12)
    return jsonify({"results": results})

def parse_form(form):
    values = {}
    errors = []
    for field, (label, low, high, default, _) in NUMERIC_FIELDS.items():
        raw = form.get(field, str(default)).strip()
        try:
            value = float(raw)
            if not low <= value <= high:
                raise ValueError
            if field in {"AGE", "ASTHMA", "CANCER", "CEBVD"} and not value.is_integer():
                raise ValueError
            values[field] = int(value) if value.is_integer() else value
        except (ValueError, TypeError):
            errors.append(f"{label} must be a number between {low} and {high}.")
    for field, options in CATEGORICAL_FIELDS.items():
        value = form.get(field, options[0])
        if value not in options:
            errors.append(f"Invalid selection for {field}.")
        else:
            values[field] = value
    for field in RFV_FIELDS:
        raw = form.get(field, "").strip()
        if raw == "":
            values[field] = np.nan
        else:
            try:
                values[field] = str(float(raw))
            except ValueError:
                errors.append(f"{field} must be a numeric NHAMCS reason-for-visit code or left blank.")
    return values, errors

def make_model_row(bundle, values):
    row = {}
    for feature in bundle["features"]:
        value = values.get(feature, np.nan)
        if feature in CATEGORICAL_FEATURES and pd.notna(value):
            # These three source columns are numeric-coded categories. During
            # training pandas reads them as floats (for example, 2.0), so keep
            # the exact same representation at prediction time.
            if feature in {"ARREMS", "EPISODE", "INJURY"}:
                row[feature] = str(float(value))
            else:
                row[feature] = str(value)
        else:
            row[feature] = value
    return pd.DataFrame([row], columns=bundle["features"])

def predict(bundle, values, task):
    model = bundle["model"]
    row = make_model_row(bundle, values)
    model_label = str(model.predict(row)[0])
    probs = model.predict_proba(row)[0]
    classes = [str(c) for c in model.named_steps["classifier"].classes_]
    if task == "triage":
        display_classes = [
            TRIAGE_CODE_TO_LABEL.get(class_name, class_name)
            for class_name in classes
        ]
        label = TRIAGE_CODE_TO_LABEL.get(model_label, model_label)
    else:
        display_classes = classes
        label = model_label
    probabilities_by_label = {
        class_name: float(probability)
        for class_name, probability in zip(display_classes, probs)
    }
    ranked = sorted(
        probabilities_by_label.items(),
        key=lambda item: item[1],
        reverse=True,
    )
    result = {
        "label": label,
        "probability": probabilities_by_label.get(label, float(max(probs))),
        "alternatives": [
            {"label": name, "probability": probability}
            for name, probability in ranked[:3]
        ],
    }
    if task == "triage":
        result["class_name"] = TRIAGE_CLASS.get(label, "moderate")
        result["level"] = TRIAGE_LABEL_TO_CODE.get(label, model_label)
        result["probabilities"] = [
            {
                "label": name,
                "level": TRIAGE_LABEL_TO_CODE.get(name, ""),
                "probability": probabilities_by_label.get(name, 0.0),
            }
            for name in TRIAGE_ORDER
        ]
    return result

@app.route("/", methods=["GET", "POST"])
def index():
    triage_bundle = load_bundle("synthetic_triage_model.joblib")
    specialty_bundle = load_bundle("specialty_model.joblib")
    triage_metrics = load_metrics("synthetic_triage_metrics.json")
    specialty_metrics = load_metrics("specialty_model.json")
    values = default_values()
    errors, triage_result, specialty_result = [], None, None
    if request.method == "POST":
        values, errors = parse_form(request.form)
        if not errors:
            if triage_bundle:
                triage_result = predict(triage_bundle, values, "triage")
            else:
                errors.append("Triage model file is missing. Run python train_model.py.")
            if specialty_bundle:
                specialty_result = predict(specialty_bundle, values, "specialty")
            else:
                errors.append("Specialty model file is missing. Run python train_model.py.")
    return render_template(
        "index.html",
        numeric_fields=NUMERIC_FIELDS,
        categorical_fields=CATEGORICAL_FIELDS,
        rfv_fields=RFV_FIELDS,
        rfv_values={
            field: "" if pd.isna(values[field]) else str(values[field])
            for field in RFV_FIELDS
        },
        rfv_descriptions={
            field: describe(values[field]) for field in RFV_FIELDS
        },
        values=values,
        errors=errors,
        triage_result=triage_result,
        specialty_result=specialty_result,
        triage_metrics=triage_metrics,
        specialty_metrics=specialty_metrics,
        model_ready=bool(triage_bundle and specialty_bundle),
    )

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False, port=5001)
