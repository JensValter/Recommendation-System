from pathlib import Path
from src.preprocessing import load_wikipedia_data, load_newsgroup_data, preprocess_for_sklearn, preprocess_for_gensim
from src.models import train_lda_model, train_kmeans_model
import joblib

def main(dataset_name: str):
    models_dir = Path("models") / dataset_name
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"1. Loading and preprocessing ({dataset_name})...")
    if dataset_name == "wiki":
        texts, titles, urls = load_wikipedia_data()
        dataset = {"texts": texts, "titles": titles, "urls": urls}
        n_clusters = 100
        num_topics = 50
    elif dataset_name == "newsgroups":
        texts, targets, target_names = load_newsgroup_data()
        dataset = {"texts": texts, "targets": targets, "target_names": target_names}
        n_clusters = 20
        num_topics = 20
    else:
        raise ValueError(f"Invalid dataset name '{dataset_name}'. Please choose from 'wiki' and 'newsgroups'.")

    X_tfidf, tfidf_vectorizer = preprocess_for_sklearn(texts)
    gensim_docs = preprocess_for_gensim(texts)

    print("2. Training the K-Means model...")
    kmeans_model, eval_score = train_kmeans_model(X_tfidf, n_clusters=n_clusters)
    print(f"   Silhouette score: {eval_score:.4f}")

    print("3. Training the LDA model...")
    lda_model, dictionary, eval_score = train_lda_model(gensim_docs, num_topics=num_topics, passes=5)
    print(f"   Coherence score (coherence value): {eval_score:.4f}")

    print(f"4. Saving models and data to {models_dir}...")
    joblib.dump(kmeans_model, models_dir / "kmeans_model.joblib")
    joblib.dump(tfidf_vectorizer, models_dir / "tfidf_vectorizer.joblib")
    joblib.dump(X_tfidf, models_dir / "X_tfidf.joblib")
    joblib.dump(lda_model, models_dir / "lda_model.joblib")
    joblib.dump(dictionary, models_dir / "dictionary.joblib")
    joblib.dump(dataset, models_dir / "dataset.joblib")
    print(f"   Finished saving all files in {models_dir}")