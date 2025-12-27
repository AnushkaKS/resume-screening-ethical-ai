import streamlit as st
import re
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# -------------------------------
# Bias Removal
# -------------------------------
def remove_sensitive_info(text):
    text = re.sub(r'\b(male|female|man|woman)\b', '', text, flags=re.I)
    text = re.sub(r'\b\d{2}\b', '', text)
    text = re.sub(r'\b(IIT|NIT|MIT|Harvard|Stanford)\b', '', text, flags=re.I)
    return text.strip()

# -------------------------------
# Dummy Trained Model (Inline)
# -------------------------------
vectorizer = TfidfVectorizer()
model = LogisticRegression()

# Sample training data (demo purpose)
X_train = [
    "python machine learning data analysis",
    "deep learning neural networks",
    "excel typing basic work",
    "no technical experience"
]
y_train = [1, 1, 0, 0]

X_vec = vectorizer.fit_transform(X_train)
model.fit(X_vec, y_train)

# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="Fair Resume Screening", layout="centered")

st.title("Fair Resume Screening System (Ethical AI)")

st.write(
    "This system screens resumes after removing sensitive attributes "
    "to ensure fair and unbiased evaluation."
)

resume_text = st.text_area("Paste Resume Text Here", height=200)

if st.button("Screen Resume"):
    if resume_text.strip() == "":
        st.warning("Please paste a resume.")
    else:
        debiased_text = remove_sensitive_info(resume_text)
        resume_vec = vectorizer.transform([debiased_text])
        prediction = model.predict(resume_vec)[0]
        confidence = model.predict_proba(resume_vec).max()

        st.subheader("🔍 Screening Result")

        if prediction == 1:
            st.success(f"✅ Candidate Recommended (Confidence: {confidence:.2f})")
        else:
            st.error(f"❌ Candidate Not Recommended (Confidence: {confidence:.2f})")

        with st.expander("View Debiased Resume"):
            st.write(debiased_text)
            # ---------- FAIRNESS EVALUATION ----------
from model.evaluate_fairness import demographic_parity

bias_gap = demographic_parity(prediction)

st.subheader("⚖️ Fairness Evaluation")
st.write(f"Demographic Parity Bias Gap: {bias_gap:.2f}")

if bias_gap < 0.1:
    st.success("Low bias detected (Fair screening)")
else:
    st.warning("Potential bias detected")
# ----------------------------------------
    st.info("Ethical AI: Sensitive attributes removed before evaluation.")
