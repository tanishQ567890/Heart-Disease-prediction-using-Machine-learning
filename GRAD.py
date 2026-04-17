import gradio as gr
import joblib
import pandas as pd
import numpy as np

# ── Load model ──────────────────────────────────────────────────────────────
model = joblib.load("heart_model.pkl")

LABEL_MAP = {
    0: " No Heart Disease",
    1: " Heart Disease – Severity 1",
    2: " Heart Disease – Severity 2",
    3: " Heart Disease – Severity 3",
    4: " Heart Disease – Severity 4",
}

# ── Prediction function ──────────────────────────────────────────────────────
def predict(age, trestbps, chol, thalch, oldpeak, ca,
            sex, cp, fbs, restecg, exang, slope, thal):
    try:
        input_df = pd.DataFrame([{
            "age":      age,
            "trestbps": trestbps,
            "chol":     chol,
            "thalch":   thalch,
            "oldpeak":  oldpeak,
            "ca":       ca,
            "sex":      sex,
            "cp":       cp,
            "fbs":      str(fbs),
            "restecg":  restecg,
            "exang":    str(exang),
            "slope":    slope,
            "thal":     thal,
        }])

        prediction  = int(model.predict(input_df)[0])
        proba       = model.predict_proba(input_df)[0]

        label = LABEL_MAP.get(prediction, "Unknown")
        class_labels = ["No Disease", "Severity 1", "Severity 2", "Severity 3", "Severity 4"]

        proba_text = "\n".join(
            [f"  {class_labels[i]}: {p*100:.1f}%" for i, p in enumerate(proba)]
        )

        result = (
            f"### {label}\n\n"
            f"**Predicted Class:** {prediction}\n\n"
            f"**Class Probabilities:**\n{proba_text}"
        )
        return result

    except Exception as e:
        return f"❌ Error: {str(e)}"


# ── Gradio Interface ─────────────────────────────────────────────────────────
with gr.Blocks(title="Heart Disease Predictor", theme=gr.themes.Soft()) as demo:

    gr.Markdown("""
    # 🫀 Heart Disease Risk Predictor
    Fill in the patient's clinical information below and click **Predict** to assess heart disease severity.
    > ⚠️ *For educational/research purposes only. Not a medical diagnosis.*
    """)

    with gr.Row():
        with gr.Column():
            gr.Markdown("Numerical Features")
            age      = gr.Number(label="Age (years)", value=52, minimum=1, maximum=120)
            trestbps = gr.Number(label="Resting Blood Pressure (mm Hg)", value=130)
            chol     = gr.Number(label="Serum Cholesterol (mg/dl)", value=240)
            thalch   = gr.Number(label="Max Heart Rate Achieved", value=150)
            oldpeak  = gr.Number(label="ST Depression (oldpeak)", value=1.0)
            ca       = gr.Number(label="Major Vessels Coloured (ca, 0–3)", value=0, minimum=0, maximum=3)

        with gr.Column():
            gr.Markdown(" Categorical Features")
            sex     = gr.Dropdown(["Male", "Female"],                                          label="Sex",                        value="Male")
            cp      = gr.Dropdown(["typical angina","atypical angina","non-anginal","asymptomatic"], label="Chest Pain Type",       value="typical angina")
            fbs     = gr.Dropdown(["TRUE", "FALSE"],                                           label="Fasting Blood Sugar > 120",  value="FALSE")
            restecg = gr.Dropdown(["normal","lv hypertrophy","st-t abnormality"],              label="Resting ECG Results",        value="normal")
            exang   = gr.Dropdown(["TRUE", "FALSE"],                                           label="Exercise-Induced Angina",    value="FALSE")
            slope   = gr.Dropdown(["upsloping","flat","downsloping"],                          label="Slope of Peak Exercise ST",  value="flat")
            thal    = gr.Dropdown(["normal","fixed defect","reversable defect"],               label="Thalassemia",                value="normal")

    predict_btn = gr.Button("🔍 Predict", variant="primary", size="lg")
    output      = gr.Markdown(label="Prediction Result")

    predict_btn.click(
        fn=predict,
        inputs=[age, trestbps, chol, thalch, oldpeak, ca,
                sex, cp, fbs, restecg, exang, slope, thal],
        outputs=output,
    )

    gr.Markdown("---\n*Model: Random Forest Classifier | Dataset: UCI Heart Disease*")

if __name__ == "__main__":
    demo.launch(share=False)