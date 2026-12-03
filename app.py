import streamlit as st
import pandas as pd
from io import StringIO
from src.preprocessing import process_pdf, process_csv, process_txt
st.title("Recommendation System")
uploaded_file = st.file_uploader("Choose a file", type=["csv", "txt", "pdf"])

if uploaded_file is not None:
    if uploaded_file.name.endswith("pdf"):
        process_pdf(uploaded_file)

    elif uploaded_file.name.endswith("csv"):
        process_csv(uploaded_file)

    elif uploaded_file.name.endswith("txt"):
        process_txt(uploaded_file)