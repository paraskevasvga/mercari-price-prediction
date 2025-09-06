"""
src/features.py
Μετασχηματισμοί features (π.χ. καθάρισμα κειμένου, ένωση τίτλου+περιγραφής).

Στόχος εδώ:
- Να έχουμε μια *πολύ απλή* συνάρτηση καθαρίσματος κειμένου (basic_clean).
- Να έχουμε μια βοήθεια (build_text) που ενώνει τίτλο + περιγραφή και τα καθαρίζει.
"""

from __future__ import annotations  # επιτρέπει future-style type hints σε παλιότερες εκδόσεις Python (ασφαλές/προαιρετικό)
import re  # το "regular expressions" module: για να αφαιρέσουμε URLs/HTML κτλ με κανόνες

def basic_clean(text: str) -> str:
    """
    Παίρνει ένα string και επιστρέφει *ελαφρά* καθαρισμένη εκδοχή του.
    - Αν δεν είναι string (None/float κ.λπ.) => γύρνα κενό.
    - Κάνε πεζοποίηση (lowercase) για ομοιομορφία.
    - Βγάλε URLs (https://..., www....) γιατί δεν προσθέτουν νόημα για τιμολόγηση.
    - Βγάλε HTML tags (π.χ. <br>).
    - Άφησε γράμματα/αριθμούς και κενά· ό,τι άλλο βάλε το ως κενό (ώστε να μη μπλέκουν σημεία στίξης).
    - Μάζεψε πολλαπλά κενά σε 1 και κάνε strip (κόψε κενά αρχής/τέλους).
    Σημείωση: Κρατάμε αριθμούς γιατί αριθμητικές πληροφορίες ("128GB") είναι χρήσιμες στην τιμή.
    """
    if not isinstance(text, str):        # αν δεν είναι string...
        return ""                        # ...γύρνα κενό string (ασφαλής default)

    text = text.lower()                  # ομοιομορφία: 'Apple' == 'apple'

    # Αφαίρεσε URL patterns: http(s)://... ή www....
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Αφαίρεσε HTML tags (π.χ. <div>, <br/>)
    text = re.sub(r"<[^>]+>", " ", text)

    # Άφησε μόνο: ελληνικά/λατινικά γράμματα, αριθμούς, κενά.
    # Οτιδήποτε άλλο (π.χ. σύμβολα , . ! ? / _ - κτλ) γίνεται κενό για απλότητα στο demo στάδιο.
    text = re.sub(r"[^0-9a-zA-Zα-ωΑ-Ωάέίήόύώϊϋΐΰ\s]", " ", text)

    # Συμπίεσε πολλαπλά κενά σε 1 και κόψε κενά άκρων
    text = re.sub(r"\s+", " ", text).strip()

    return text

def build_text(title: str, description: str | None = None) -> str:
    """
    Ενώνει 'title' + 'description' σε *ένα* κείμενο αφού τα καθαρίσει με basic_clean.
    - Γιατί: το μοντέλο μας (στην αρχή) θα παίρνει ένα ενιαίο text input.
    - Αν δεν υπάρχει description, απλά καθάρισε τον τίτλο.
    """
    title_clean = basic_clean(title)                 # καθάρισε τίτλο
    desc_clean = basic_clean(description or "")      # καθάρισε περιγραφή (ή κενό αν None)
    full = f"{title_clean} {desc_clean}".strip()     # ενώσ’ τα με ένα κενό ανάμεσα
    return full
