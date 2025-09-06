"""
api/schemas.py
Ορισμοί των JSON "μοντέλων" με Pydantic.
- PredictRequest: τι ΠΕΡΙΜΕΝΕΙ το /predict (είσοδος).
- PredictResponse: τι ΕΠΙΣΤΡΕΦΕΙ το /predict (έξοδος).
"""

from pydantic import BaseModel  # Base class για να δηλώνουμε "σχήματα" JSON

class PredictRequest(BaseModel):
    # Τι πεδία περιμένουμε από τον πελάτη (client) στο JSON σώμα του POST:
    title: str         # υποχρεωτικό string (π.χ. "Apple iPhone 12 128GB")
    description: str   # υποχρεωτικό string (π.χ. "Used, good condition")

class PredictResponse(BaseModel):
    # Τι πεδίο θα επιστρέψουμε στο JSON της απάντησης:
    predicted_price: float