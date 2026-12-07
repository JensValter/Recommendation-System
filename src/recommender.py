import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def getClusterIndices(kmeans, cluster):
    return np.where(kmeans.labels_ == cluster)[0]


def get_best_candidates(vec, X_tfidf, indices, n=5):
    cluster_vectors = X_tfidf[indices]
    scores = cosine_similarity(vec, cluster_vectors)[0]

    pairs = []
    for i in range(len(indices)):
        pairs.append((scores[i], indices[i]))

    pairs.sort(reverse=True)

    return pairs[:n]

def get_topic_words(topicGroups, lda, n=5):
    bestGroup = topicGroups[0]
    for group in topicGroups:
        if group[1] > bestGroup[1]:
            bestGroup = group

    topic_id = bestGroup[0]
    prob = bestGroup[1]

    words = []
    for word, weight in lda.show_topic(topic_id, n):
        words.append(word)

    return words, prob
