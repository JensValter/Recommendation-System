from pathlib import Path
from src.preprocessing import load_data, preprocess_for_sklearn, preprocess_for_gensim
from src.models import train_lda_model, train_kmeans_model
import joblib

def main():
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)

    print("1. Loading and preprocessing data...")
    texts, targets, target_names = load_data()
    X_tfidf, tfidf_vectorizer = preprocess_for_sklearn(texts)
    gensim_docs = preprocess_for_gensim(texts)

    print("2. Training the K-Means model...")
    kmeans_model, cluster_labels, eval_score = train_kmeans_model(X_tfidf, n_clusters=20)
    print(f"   Silhouette score: {eval_score:.4f}")

    print("3. Training the LDA model...")
    lda_model, dictionary, eval_score = train_lda_model(gensim_docs, num_topics=20, passes=5)
    print(f"   Coherence score (coherence value): {eval_score:.4f}")

    print("4. Saving models and data to models/...")
    joblib.dump(kmeans_model, models_dir / "kmeans_model.joblib")
    joblib.dump(cluster_labels, models_dir / "cluster_labels.joblib")
    joblib.dump(tfidf_vectorizer, models_dir / "tfidf_vectorizer.joblib")
    joblib.dump(X_tfidf, models_dir / "X_tfidf.joblib")
    joblib.dump(lda_model, models_dir / "lda_model.joblib")
    joblib.dump(dictionary, models_dir / "dictionary.joblib")
    joblib.dump({"texts": texts, "targets": targets, "target_names": target_names}, models_dir / "dataset.joblib")
    print("Finished saving all files in models/")


if __name__ == "__main__":
    main()
