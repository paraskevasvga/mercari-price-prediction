import streamlit as st
import requests
import json
from pathlib import Path

from src.utils import load_models
from src.features import basic_clean, build_text
from src.models.ensemble import weighted_ensemble

# --------------------------------------
# Config
# --------------------------------------
MODELS_DIR = "models"
DEFAULT_API_URL = "http://127.0.0.1:8000/predict"

backend_mode = st.sidebar.selectbox("Backend mode", ["Local models", "API (FastAPI)"])
model_choice = st.sidebar.selectbox("Model", ["ridge", "sgd", "llm", "ensemble"])

# --------------------------------------
# Cache local models
# --------------------------------------
@st.cache_resource(show_spinner=True)
def get_local_models():
    # φορτώνει ridge + sgd
    return load_models(MODELS_DIR, ["ridge", "sgd"])

# --------------------------------------
# Cache ensemble weights
# --------------------------------------
@st.cache_resource(show_spinner=True)
def get_ensemble_weights():
    weights_path = Path(MODELS_DIR) / "ensemble_weights.json"
    if weights_path.exists():
        try:
            with weights_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
                return data.get("weights", {"ridge": 0.6, "sgd": 0.4})
        except Exception as e:
            st.warning(f"⚠️ Failed to load ensemble_weights.json, using default. Reason: {e}")
    return {"ridge": 0.6, "sgd": 0.4}

# --------------------------------------
# Prediction functions
# --------------------------------------
def predict_local(title: str, description: str, model: str) -> float:
    models = get_local_models()
    weights = get_ensemble_weights()
    text = build_text(title, description)

    preds = {}
    for name, mdl in models.items():
        preds[name] = float(mdl.predict([text])[0])

    if model == "ridge":
        return preds["ridge"]
    elif model == "sgd":
        return preds["sgd"]
    elif model == "ensemble":
        return float(weighted_ensemble(preds, weights)[0])
    elif model == "llm":
        raise ValueError("⚠️ Το LLM δεν είναι διαθέσιμο σε Local mode. Διάλεξε API mode.")
    else:
        raise ValueError(f"Unknown model: {model}")

def predict_via_api(title: str, description: str, api_url: str, model: str) -> float:
    payload = {"title": title, "description": description, "model": model}
    r = requests.post(api_url, json=payload, timeout=60)
    r.raise_for_status()
    data = r.json()
    return float(data["predicted_price"])

# --------------------------------------
# UI
# --------------------------------------
st.title("💸 Product Price Predictor")

st.markdown(
    "Δώσε **τίτλο** και **περιγραφή** προϊόντος.\n\n"
    "Μπορείς να επιλέξεις Ridge, SGD, LLM ή Ensemble."
)

api_url = None
if backend_mode == "API (FastAPI)":
    api_url = st.sidebar.text_input("API URL", value=DEFAULT_API_URL)

# Form inputs
with st.form("predict_form"):
    title = st.text_input("Title", placeholder="π.χ. Apple iPhone 12 128GB used")
    description = st.text_area("Description", placeholder="π.χ. Good condition, slight scratches", height=120)
    submitted = st.form_submit_button("Predict")

# --------------------------------------
# Run prediction
# --------------------------------------
if submitted:
    if not title.strip():
        st.error("⚠️ Συμπλήρωσε τουλάχιστον Title (Description optional).")
        st.stop()

    try:
        if backend_mode == "Local models":
            pred_price = predict_local(title, description, model_choice)
        else:
            pred_price = predict_via_api(title, description, api_url, model_choice)

        st.metric("Predicted price", f"{pred_price:,.2f}")
        with st.expander("🧹 Cleaned text the model actually saw"):
            st.write(basic_clean(build_text(title, description)))

        st.success("Prediction completed.")

    except Exception as e:
        st.error(f"❌ Σφάλμα: {e}")

