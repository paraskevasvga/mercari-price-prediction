"""
src/models/llm_price.py
Καλεί το τοπικό Ollama server για να πάρει ΜΙΑ αριθμητική πρόβλεψη τιμής.
Χρησιμοποιείται ως "τρίτο σήμα" στο ensemble.
"""

from __future__ import annotations
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import re
import requests
from typing import Optional

def _extract_number(text: str) -> float:
    """
    Παίρνει την πρώτη εμφανή αριθμητική τιμή από ένα κείμενο (π.χ. '231.50').
    Αν δεν βρει τίποτα, σηκώνει ValueError.
    """
    m = re.search(r"[-+]?\d+(\.\d+)?", text)
    if not m:
        raise ValueError(f"No numeric value found in: {text!r}")
    return float(m.group(0))

def ollama_predict_price(
    title: str,
    description: str,
    model: str = "llama3.2:3b",
    url: str = "http://localhost:11434/api/generate",
    timeout: int = 20,
) -> float:
    """
    Στέλνει prompt στο Ollama και επιστρέφει ΜΟΝΟ αριθμό (float) ως τιμή.
    """
    prompt = f"""
You are a pricing model. Given a product title and description, output ONLY a single number:
- No currency symbol
- No words, no units
- Use a dot for decimals
Title: {title}
Description: {description}
Price:
""".strip()

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.0},
    }
    r = requests.post(url, json=payload, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    # ollama /generate επιστρέφει πεδίο 'response' με το κείμενο του μοντέλου
    raw = data.get("response", "")
    return _extract_number(raw)



# Φόρτωσε fine-tuned LLM μία φορά
_device = "cpu"
_model_id = "Paris7vog/llama1b-mercari-finetuned-5k"

_ft_tokenizer = AutoTokenizer.from_pretrained(_model_id)
_ft_model = AutoModelForCausalLM.from_pretrained(_model_id).to(_device)

def finetuned_llm_predict_price(title: str, desc: str, max_length: int = 128) -> float:
    prompt = f"Product: {title}\nDescription: {desc}\nPredict a fair price as a single number (no currency symbols, no text, just the number):"
    inputs = _ft_tokenizer(prompt, return_tensors="pt").to(_device)

    with torch.no_grad():
        outputs = _ft_model.generate(
            **inputs,
            max_length=inputs["input_ids"].shape[1] + 20,
            do_sample=False
        )

    decoded = _ft_tokenizer.decode(outputs[0], skip_special_tokens=True)

    # προσπάθησε να πιάσεις αριθμό από το τέλος
    try:
        return _extract_number(decoded)
    except Exception:
        return 0.0
