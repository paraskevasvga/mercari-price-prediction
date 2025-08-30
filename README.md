# Product Price Prediction (mini-ensemble)

Μικρό project: πρόβλεψη τιμής προϊόντος από κείμενο (τίτλος/περιγραφή).
Θα χτίσουμε baseline (TF-IDF + Ridge), μετά GBM/Transformer, και τελικό ensemble.
Περιλαμβάνει REST API (FastAPI) & mini UI (Streamlit).

## Γρήγορα βήματα (θα συμπληρωθούν)
1) `conda activate project`
2) Εκπαίδευση (baseline): `python -m src.train`  _(θα προστεθεί)_
3) API: `uvicorn api.app:app --reload`  → `http://127.0.0.1:8000/docs`
4) UI: `streamlit run app/streamlit_app.py`

## Δομή φακέλων
- `src/` κώδικας λογικής (data, features, models, train)
- `api/` FastAPI app
- `app/` Streamlit UI
- `data/` τοπικά δεδομένα (εκτός git)
- `models/` αποθηκευμένα μοντέλα (εκτός git)
- `notebooks/` EDA
