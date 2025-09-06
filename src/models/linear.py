"""
src/models/linear.py
Baseline: TF-IDF vectorizer (κειμενο -> features) + Ridge Regression (πρόβλεψη συνεχούς τιμής).

Γιατί Ridge;
- Είναι γραμμικό μοντέλο παλινδρόμησης με L2 κανονικοποίηση.
- Συνεργάζεται άψογα με sparse TF-IDF features (πολλές διαστάσεις, αραιότητα).
- Είναι σταθερό και γρήγορο baseline για να "πατήσεις" πάνω του.

Γιατί Pipeline;
- Για να δένουμε τον vectorizer και το μοντέλο σε ΕΝΑ αντικείμενο.
- Έτσι στο .fit() κάνει πρώτα TF-IDF, μετά Ridge. Στο .predict() τα εφαρμόζει με την ίδια σειρά.
"""

from __future__ import annotations
from typing import Tuple

from sklearn.pipeline import Pipeline  # "αλυσίδα" βημάτων: vectorizer -> model
from sklearn.feature_extraction.text import TfidfVectorizer  # μετατροπή κειμένου σε αριθμητικά features
from sklearn.linear_model import Ridge  # γραμμική παλινδρόμηση με L2 κανονικοποίηση
from sklearn.linear_model import SGDRegressor


# Rigde
def make_tfidf_ridge(
    ngram_range: Tuple[int, int] = (1, 2),
    max_features: int = 20000,
    min_df: int = 1,
    alpha: float = 1.0,
) -> Pipeline:
    """
    Κατασκευάζει και επιστρέφει ένα sklearn Pipeline: [TF-IDF] -> [Ridge].

    Παράμετροι (γιατί υπάρχουν και τι σημαίνουν):
    - ngram_range: (min_n, max_n)
        (1,1) = μόνο μονολέξεις, (1,2) = μονολέξεις + διλέξεις, (1,3) = μέχρι τριλέξεις.
        Περισσότερα n-grams => καλύτερη κάλυψη φράσεων αλλά αυξάνει τα features.
    - max_features:
        Μέγιστος αριθμός χαρακτηριστικών (όροι/φράσεις) που θα κρατήσει ο TF-IDF.
        Το βάζουμε για να ελέγχουμε μνήμη/ταχύτητα. 20k είναι safe baseline.
    - min_df:
        Ελάχιστη συχνότητα εμφάνισης ενός όρου (document frequency). Αν βάλεις 2,
        αγνοούνται όροι που εμφανίζονται μόνο σε 1 κείμενο (μειώνεις θόρυβο).
    - alpha (Ridge):
        Ισχύς L2 κανονικοποίησης. Μεγαλύτερο alpha => πιο "συγκρατημένο" μοντέλο (λιγότερο overfitting).

    Επιστρέφει:
    - sklearn Pipeline που μπορείς να .fit(X_train, y_train) και .predict(X_test).
    """

    # Σημείωση για lowercase:
    # Το TfidfVectorizer από μόνο του μπορεί να κάνει lowercase.
    # Εμείς ήδη κάνουμε lowercase στη basic_clean(), οπότε θέτουμε lowercase=False για να μην το ξανακάνει (λίγο πιο γρήγορο).
    vectorizer = TfidfVectorizer(
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
        lowercase=False,   # ΔΕΝ θέλουμε διπλή πεζοποίηση (την κάναμε ήδη στο features.basic_clean)
        strip_accents=None # αν θέλαμε, θα αφαιρούσαμε τόνους. Το αφήνουμε None προς το παρόν.
    )

    # Ridge Regression: γραμμικό μοντέλο που λειτουργεί καλά με πολλά, αραιά features
    model = Ridge(alpha=alpha, random_state=42)

    # Pipeline: πρώτα TF-IDF, μετά Ridge
    pipe = Pipeline(
        steps=[
            ("tfidf", vectorizer),
            ("ridge", model),
        ]
    )

    return pipe


#ElasticNet Ridge+Lasso
def make_tfidf_sgd(
    ngram_range: Tuple[int, int] = (1, 2),
    max_features: int = 20000,
    min_df: int = 1,
    alpha: float = 0.0001,
    l1_ratio: float = 0.15,
    max_iter: int = 1000,
    tol: float = 1e-3,
    random_state: int = 42,
) -> Pipeline:
    """
    Κατασκευάζει και επιστρέφει ένα sklearn Pipeline: [TF-IDF] -> [SGDRegressor με ElasticNet].

    Παράμετροι:
    - ngram_range: (min_n, max_n)
        Όπως και στο Ridge, καθορίζει μέγεθος n-grams.
    - max_features:
        Μέγιστος αριθμός χαρακτηριστικών που θα κρατήσει ο TF-IDF.
    - min_df:
        Ελάχιστη συχνότητα εμφάνισης ενός όρου.
    - alpha (SGDRegressor):
        Ισχύς κανονικοποίησης (regularization). Όσο μεγαλύτερο, τόσο πιο “μαζεμένο” μοντέλο.
    - l1_ratio:
        Αναλογία L1/L2 regularization (0 = μόνο L2, 1 = μόνο L1).
    - max_iter:
        Μέγιστος αριθμός εποχών (περασμάτων πάνω από τα δεδομένα).
    - tol:
        Κριτήριο τερματισμού (αν δεν βελτιώνεται αρκετά το loss).
    - random_state:
        Για αναπαραγωγιμότητα.

    Τι κάνει:
    - Ο TF-IDF μετατρέπει κείμενα σε sparse διανύσματα.
    - Ο SGDRegressor (με penalty='elasticnet') κάνει στοχαστική εκπαίδευση με συνδυασμό L1+L2.
    - Είναι χρήσιμος σε μεγάλα sparse datasets γιατί είναι γρήγορος και scalable.
    """

    # Vectorizer: ίδιος με του Ridge
    vectorizer = TfidfVectorizer(
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
        lowercase=False,  # ήδη κάνουμε lowercase στο features.basic_clean()
        strip_accents=None
    )

    # SGD Regressor: γραμμικό μοντέλο με elasticnet penalty
    model = SGDRegressor(
        loss="squared_error",    # MSE
        penalty="elasticnet",    # συνδυασμός L1 + L2
        alpha=alpha,
        l1_ratio=l1_ratio,
        max_iter=max_iter,
        tol=tol,
        random_state=random_state,
    )

    # Pipeline: πρώτα TF-IDF, μετά SGD Regressor
    pipe = Pipeline(
        steps=[
            ("tfidf", vectorizer),
            ("sgd", model),
        ]
    )

    return pipe
