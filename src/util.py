from pathlib import Path
import joblib

g_loaded_path = None
g_vectorizer = None
g_kmeans = None
g_X_tfidf = None
g_lda = None
g_dictionary = None
g_dataset = None

# without this caching mechanism the joblib data would have to be loaded each time user interacts with UI
def get_models(path):
    global g_loaded_path,g_vectorizer, g_kmeans, g_X_tfidf, g_lda, g_dictionary, g_dataset
    if g_loaded_path != path:
        folder = Path(path)
        g_vectorizer = joblib.load(folder / "tfidf_vectorizer.joblib")
        g_kmeans = joblib.load(folder / "kmeans_model.joblib")
        g_X_tfidf = joblib.load(folder / "X_tfidf.joblib")
        g_lda = joblib.load(folder / "lda_model.joblib")
        g_dictionary = joblib.load(folder / "dictionary.joblib")
        g_dataset = joblib.load(folder / "dataset.joblib")
        g_loaded_path = path
    return g_vectorizer, g_kmeans, g_X_tfidf, g_lda, g_dictionary, g_dataset