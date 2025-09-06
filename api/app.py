from fastapi import FastAPI
from pydantic import BaseModel
from typing import Literal
import json
from pathlib import Path

from src.utils import load_models
from src.features import basic_clean
from src.models.ensemble import weighted_ensemble
from src.models.llm_price import ollama_predict_price

# --------------------------------------------------
# Load Ridge + SGD models
# --------------------------------------------------
MODELS = load_models("models", ["ridge", "sgd"])

# --------------------------------------------------
# Load ensemble weights
# --------------------------------------------------
ENSEMBLE_WEIGHTS = {"ridge": 0.6, "sgd": 0.4}  # fallback
weights_path = Path("models/ensemble_weights.json")
if weights_path.exists():
    try:
        with weights_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
            ENSEMBLE_WEIGHTS = data.get("weights", ENSEMBLE_WEIGHTS)
    except Exception as e:
        print("⚠️ Failed to load ensemble_weights.json, using fallback:", e)

# --------------------------------------------------
# FastAPI app
# --------------------------------------------------
app = FastAPI(title="Price Prediction API", version="1.0")


class PredictRequest(BaseModel):
    title: str
    description: str
    model: Literal["ridge", "sgd", "llm", "ensemble"] = "ensemble"


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(req: PredictRequest):
    text = basic_clean(req.title + " " + req.description)

    preds = {}
    # Ridge + SGD
    for name, model in MODELS.items():
        preds[name] = float(model.predict([text])[0])

    # LLM
    if req.model == "llm" or req.model == "ensemble":
        try:
            preds["llm"] = ollama_predict_price(req.title, req.description, model="llama3.2:3b")
        except Exception as e:
            preds["llm"] = None
            print("⚠️ LLM call failed:", e)

    # Final output
    if req.model == "ridge":
        final = preds["ridge"]
    elif req.model == "sgd":
        final = preds["sgd"]
    elif req.model == "llm":
        final = preds["llm"]
    elif req.model == "ensemble":
        # Χρησιμοποιούμε ridge + sgd + llm (αν υπάρχει)
        weights = ENSEMBLE_WEIGHTS.copy()
        if preds.get("llm") is None:
            weights = {k: v for k, v in weights.items() if k in ["ridge", "sgd"]}
            s = sum(weights.values())
            weights = {k: v / s for k, v in weights.items()}
        final = weighted_ensemble(preds, weights)[0]
    else:
        return {"error": f"Unknown model: {req.model}"}

    return {"predicted_price": final, "all_models": preds}
