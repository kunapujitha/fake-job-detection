import streamlit as st
import requests
import pandas as pd

st.set_page_config(page_title="Fake Job Detector", layout="centered")

st.title("💼 Fake Job Detection System")
st.write("Check whether a job posting is REAL or FAKE")

# Sidebar
st.sidebar.title("📊 About Project")
st.sidebar.info("""
This project detects fake job postings using ML.

Technologies:
- Python
- Scikit-learn
- FastAPI
- Streamlit
""")

# Session state
if "history" not in st.session_state:
    st.session_state.history = []

if "user_input" not in st.session_state:
    st.session_state.user_input = ""

# Buttons
col1, col2 = st.columns(2)

with col1:
    if st.button("🧪 Test Fake Example"):
        st.session_state.user_input = "Earn money fast without experience work from home"

with col2:
    if st.button("🧪 Test Real Example"):
        st.session_state.user_input = "Looking for a software engineer with experience in Python and ML"

# Input
user_input = st.text_area("📄 Enter Job Description", value=st.session_state.user_input)

# Prediction
if st.button("🔍 Check Job"):
    if user_input.strip() == "":
        st.warning("Enter job description")
    else:
        with st.spinner("Analyzing..."):
            response = requests.post(
                "http://127.0.0.1:8000/predict",
                params={"text": user_input}
            )

            result = response.json()

        prediction = result["prediction"]
        confidence = result["confidence"]
        words = result["important_words"]

        st.success(f"Result: {prediction}")
        st.write(f"Confidence: {confidence}%")

        st.progress(int(confidence))

        st.write("### 🔍 Important Words:")
        for w in words:
            st.write(f"- {w}")

        # Save history
        st.session_state.history.append((user_input, prediction, confidence))

        # Download report
        report = f"""
Job Description:
{user_input}

Prediction: {prediction}
Confidence: {confidence}%
Important Words: {words}
"""
        st.download_button("📥 Download Report", report)

# History
st.write("## 📜 History")
for h in st.session_state.history:
    st.write(f"📝 {h[0][:50]}... → {h[1]} ({h[2]}%)")

# File Upload
st.write("## 📁 Upload CSV File")

file = st.file_uploader("Upload file")

if file:
    df = pd.read_csv(file)
    st.write(df.head())

    if st.button("Analyze File"):
        results = []

        for text in df['description'].dropna():
            response = requests.post(
                "http://127.0.0.1:8000/predict",
                params={"text": text}
            )
            res = response.json()
            results.append(res["prediction"])

        df['Prediction'] = results
        st.write(df.head())