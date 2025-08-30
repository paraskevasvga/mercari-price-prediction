"""
api/app.py
FastAPI app (REST). Για τώρα μόνο healthcheck.
"""
from fastapi import FastAPI
app = FastAPI(title="Price API (skeleton)")

@app.get("/health")
def health():
    return {"status": "ok"}
