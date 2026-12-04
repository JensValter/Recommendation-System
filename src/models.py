from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from gensim.corpora import Dictionary
from gensim.models import LdaModel, CoherenceModel

def train_kmeans_model(X_tfidf, n_clusters=20, random_state=42):
    kmeans_model = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init="auto"
    )
    cluster_labels = kmeans_model.fit_predict(X_tfidf)

    eval_score = silhouette_score(
        X_tfidf,
        cluster_labels,
        sample_size=5000,
        random_state=random_state
    )

    return kmeans_model, cluster_labels, eval_score

def train_lda_model(gensim_docs, num_topics=20, passes=5, random_state=42):
    dictionary = Dictionary(gensim_docs)
    dictionary.filter_extremes(no_below=5, no_above=0.95)

    corpus = [dictionary.doc2bow(doc) for doc in gensim_docs]

    lda_model = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=num_topics,
        passes=passes,
        random_state=random_state
    )

    coherence_model = CoherenceModel(
        model=lda_model,
        texts=gensim_docs,
        dictionary=dictionary,
        coherence='c_v'
    )
    eval_score = coherence_model.get_coherence()

    return lda_model, dictionary, eval_score
