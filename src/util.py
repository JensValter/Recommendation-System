from pathlib import Path
import joblib

g_loaded = False
g_vectorizer = None
g_kmeans = None
g_X_tfidf = None
g_lda = None
g_dictionary = None
g_dataset = None

# without this caching mechanism the joblib data would have to be loaded each time user interacts with UI
def get_models(path):
    global g_loaded, g_vectorizer, g_kmeans, g_X_tfidf, g_lda, g_dictionary, g_dataset
    if not g_loaded:
        path = Path(path)
        g_vectorizer = joblib.load(path / "tfidf_vectorizer.joblib")
        g_kmeans = joblib.load(path / "kmeans_model.joblib")
        g_X_tfidf = joblib.load(path / "X_tfidf.joblib")
        g_lda = joblib.load(path / "lda_model.joblib")
        g_dictionary = joblib.load(path / "dictionary.joblib")
        g_dataset = joblib.load(path / "dataset.joblib")
        g_loaded = True
    return g_vectorizer, g_kmeans, g_X_tfidf, g_lda, g_dictionary, g_dataset