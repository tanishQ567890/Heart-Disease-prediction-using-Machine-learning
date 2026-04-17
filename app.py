from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

# Load the trained Random Forest model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "heart_model.pkl")
model = joblib.load(MODEL_PATH)

# Label mapping for prediction output
LABEL_MAP = {
    0: ("No Heart Disease", "success"),
    1: ("Low Risk", "success"),
    2: ("Moderate Risk", "warning"),
    3: ("High Risk", "danger"),
    4: ("Very High Risk", "danger"),
}

FEATURE_COLUMNS = ['age', 'trestbps', 'chol', 'thalch', 'oldpeak', 'ca',
                   'sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'thal']


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)

        input_df = pd.DataFrame([{
            "age":      float(data["age"]),
            "trestbps": float(data["trestbps"]),
            "chol":     float(data["chol"]),
            "thalch":   float(data["thalch"]),
            "oldpeak":  float(data["oldpeak"]),
            "ca":       float(data["ca"]),
            "sex":      data["sex"],
            "cp":       data["cp"],
            "fbs":      data["fbs"],
            "restecg":  data["restecg"],
            "exang":    data["exang"],
            "slope":    data["slope"],
            "thal":     data["thal"],
        }])

        prediction = int(model.predict(input_df)[0])
        proba = model.predict_proba(input_df)[0].tolist()

        label, severity = LABEL_MAP.get(prediction, ("Unknown", "secondary"))

        return jsonify({
            "prediction": prediction,
            "label": label,
            "severity": severity,
            "probabilities": {str(i): round(p * 100, 2) for i, p in enumerate(proba)},
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True, port=5000)