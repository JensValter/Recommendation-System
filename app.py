from pathlib import Path
import joblib
import streamlit as st
from src.preprocessing import process_pdf, process_csv, process_txt, preprocess_for_gensim, extract_topics
from src.util import get_models
from src.recommender import getClusterIndices, get_best_candidates, get_topic_words

st.title("Recommendation System")
uploaded_file = st.file_uploader("Choose a file", type=["csv", "txt", "pdf"])

if uploaded_file is not None:
    uploadConfirmation = st.empty()
    uploadConfirmation.success("File Uploaded")

    with st.spinner("Generating Recommendations"):

        processedText = ""

        if uploaded_file.name.endswith("pdf"):
            processedText = process_pdf(uploaded_file)

        elif uploaded_file.name.endswith("csv"):
            processedText = process_csv(uploaded_file)

        elif uploaded_file.name.endswith("txt"):
            processedText = process_txt(uploaded_file)

        if(processedText != ""):
            vectorizer, kmeans, X_tfidf, lda, dictionary, dataset = get_models("models")

            vec = vectorizer.transform([processedText])
            cluster = kmeans.predict(vec)[0]

            indices = getClusterIndices(kmeans, cluster)
            best = get_best_candidates(vec, X_tfidf, indices)

            texts = []
            for score, index in best:
                texts.append(dataset["texts"][index])

            word_list = preprocess_for_gensim(texts)
            topics = extract_topics(word_list, dictionary, lda)

            st.subheader("Recommended Documents")
            i = 1
            for doc_topics in topics:
                words, prob = get_topic_words(doc_topics, lda)
                score = best[i - 1][0]
                with st.expander(f"Document #{i} {words} - Similarity: {score:.3f}"):
                    st.write(texts[i - 1])
                i += 1


    uploadConfirmation.empty()
