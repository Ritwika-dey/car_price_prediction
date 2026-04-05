"""
app.py  –  Flask backend for CarPrice Predictor
Run:  python app.py
"""

from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

# ── Load saved artefacts ───────────────────────────────────────────────────────
BASE = os.path.dirname(__file__)

with open(os.path.join(BASE, "model.pkl"), "rb") as f:
    model = pickle.load(f)

with open(os.path.join(BASE, "preprocessor.pkl"), "rb") as f:
    preprocessor = pickle.load(f)

with open(os.path.join(BASE, "label_encoder.pkl"), "rb") as f:
    le = pickle.load(f)

with open(os.path.join(BASE, "model_classes.pkl"), "rb") as f:
    model_classes = pickle.load(f)


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html", car_models=sorted(model_classes))


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        model_name      = data["model"]
        vehicle_age     = int(data["vehicle_age"])
        km_driven       = int(data["km_driven"])
        seller_type     = data["seller_type"]
        fuel_type       = data["fuel_type"]
        transmission    = data["transmission_type"]
        mileage         = float(data["mileage"])
        engine          = int(data["engine"])
        max_power       = float(data["max_power"])
        seats           = int(data["seats"])

        # Label-encode the car model
        model_encoded = le.transform([model_name])[0]

        # Build a DataFrame matching the training schema
        row = pd.DataFrame([{
            "model"            : model_encoded,
            "vehicle_age"      : vehicle_age,
            "km_driven"        : km_driven,
            "seller_type"      : seller_type,
            "fuel_type"        : fuel_type,
            "transmission_type": transmission,
            "mileage"          : mileage,
            "engine"           : engine,
            "max_power"        : max_power,
            "seats"            : seats,
        }])

        # The preprocessor expects categorical cols first, then numeric
        # reorder to match training order
        row = row[["seller_type", "fuel_type", "transmission_type",
                   "model", "vehicle_age", "km_driven",
                   "mileage", "engine", "max_power", "seats"]]

        X = preprocessor.transform(row)
        price = model.predict(X)[0]

        return jsonify({"success": True, "price": round(float(price), 2)})

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400


@app.route("/models")
def get_models():
    return jsonify(sorted(model_classes))


import os
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)