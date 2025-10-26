import streamlit as st
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# Title and Header
st.set_page_config(page_title="AI Resume Matcher", page_icon="💼", layout="centered")
st.title("💼 AI Resume Matcher")
st.write("Find the best matching jobs for your resume using AI embeddings!")

# Load dataset
df = pd.read_csv("jobs.csv")

# Load model
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

# Encode job descriptions
job_embeddings = model.encode(df['description'].tolist())
index = faiss.IndexFlatL2(job_embeddings.shape[1])
index.add(np.array(job_embeddings))

# User input
resume_text = st.text_area("📄 Paste your resume or skills here:")

if st.button("🔍 Find Matching Jobs"):
    if resume_text.strip() == "":
        st.warning("Please enter your resume text.")
    else:
        with st.spinner("Analyzing your resume..."):
            resume_embedding = model.encode([resume_text])
            D, I = index.search(resume_embedding, k=3)
            st.success("Here are your top matches:")

            for idx in I[0]:
                st.write(f"### 🧾 {df.iloc[idx]['title']}")
                st.write(df.iloc[idx]['description'])
                st.markdown("---")

st.markdown("📢 *Built by Abhisek Senapati using AI embeddings*")
