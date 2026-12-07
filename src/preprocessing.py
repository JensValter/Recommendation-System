import csv
import re

import pandas as pd
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import TfidfVectorizer

from src.stopwords import ALL_STOP_WORDS
from pypdf import PdfReader

def load_data():
    data = fetch_20newsgroups(subset='all', remove=('headers', 'footers', 'quotes'))
    return data.data, data.target, data.target_names

def preprocess_for_gensim(texts):
    processed_docs = []
    for doc in texts:
        words = [
            w for w in re.findall(r'\b[a-z]{3,}\b', doc.lower())
            if w not in ALL_STOP_WORDS
        ]
        processed_docs.append(words)
    return processed_docs

def preprocess_for_sklearn(texts):
    stop_words = list(ALL_STOP_WORDS)

    tfidf_vectorizer = TfidfVectorizer(max_df=0.95, min_df=5, stop_words=stop_words)
    X_tfidf = tfidf_vectorizer.fit_transform(texts)

    return X_tfidf, tfidf_vectorizer


def extract_topics(word_lists, dictionary, lda):
    topics = []
    for words in word_lists:
        topics.append(lda.get_document_topics(dictionary.doc2bow(words)))
    return topics


def process_pdf(file):
    reader = PdfReader(file)
    text = ""
    for page in reader.pages:
        text += (page.extract_text() + " ")
    return text

def process_csv(file):
    data = pd.read_csv(file).fillna("")
    return data.to_string(index=False, header=False)

def process_txt(file):
    return file.read().decode("utf-8")