import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from extractor import extract_information
from model_utils import make_X

st.set_page_config(page_title="CV Information Extractor", page_icon="📄", layout="wide")

MODEL_PATH = Path(__file__).parent / "cv_category_model.joblib"

SAMPLE_CV = """JANE DOE
Data Analyst

Summary
Detail-oriented analyst with 4 years of experience turning data into decisions.
Contact: jane.doe@example.com | +1 (555) 123-4567 | linkedin.com/in/janedoe

Skills
Python, SQL, Excel, Power BI, Tableau, Data visualization, Statistics

Experience
Data Analyst
Mar 2021 - Present
Built dashboards and automated weekly reporting.

Junior Analyst
Jun 2019 - Feb 2021
Cleaned and analysed sales data.

Education
Bachelor of Science in Statistics, Cairo University
2015 - 2019
"""


# ----------------------------------------------------------------- helpers
@st.cache_resource(show_spinner=False)
def _load(path: str, mtime: float):
    return joblib.load(path)          # only successful loads are cached


def load_model():
    if not MODEL_PATH.exists():
        return None, "missing"
    try:
        return _load(str(MODEL_PATH), MODEL_PATH.stat().st_mtime), None
    except Exception as e:             # e.g. scikit-learn version mismatch
        return None, str(e)


def read_cv(uploaded) -> str:
    name = uploaded.name.lower()
    data = uploaded.getvalue()
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)
    if name.endswith(".docx"):
        import docx
        return "\n".join(p.text for p in docx.Document(io.BytesIO(data)).paragraphs)
    return data.decode("utf-8", errors="ignore")


def predict_category(model, text):
    X = make_X(pd.DataFrame({"text": [text]}))
    pred = model.predict(X)[0]
    top = None
    try:
        if hasattr(model, "predict_proba"):
            s = model.predict_proba(X)[0]
        else:
            d = model.decision_function(X)[0]
            s = np.exp(d - d.max()) / np.exp(d - d.max()).sum()   # relative score, not calibrated
        idx = np.argsort(s)[::-1][:3]
        top = pd.Series(s[idx], index=np.array(model.classes_)[idx], name="relative score")
    except Exception:
        pass
    return pred, top


# ----------------------------------------------------------------- sidebar
model, model_err = load_model()
with st.sidebar:
    st.header("📄 CV Extractor")
    st.write("Upload a CV and get its **skills, job titles, education and contacts** as structured data, "
             "plus a predicted **job category**.")
    if model is not None:
        st.success("Category model loaded")
    elif model_err == "missing":
        st.info("No `cv_category_model.joblib` found, so only extraction is shown. "
                "See the README to add the model.")
    else:
        st.warning(f"Could not load the model (check scikit-learn version): {model_err}")
    st.caption("Rule-based extraction: works best on CVs with standard headings "
               "(Skills, Experience, Education). Scanned PDFs (images) are not supported.")

# ----------------------------------------------------------------- input
st.title("CV Information Extractor")

src = st.radio("Input", ["Upload file", "Paste text"], horizontal=True)
text = ""

if src == "Upload file":
    up = st.file_uploader("PDF, DOCX or TXT", type=["pdf", "docx", "txt"])
    if up is not None:
        text = read_cv(up)
else:
    st.button("Load sample CV", on_click=lambda: st.session_state.update(cv_text=SAMPLE_CV))
    text = st.text_area("Paste the CV text", height=260, key="cv_text")

if not text.strip():
    if src == "Upload file":
        st.info("Upload a CV to start, or switch to **Paste text** to try the sample.")
    st.stop()

# ----------------------------------------------------------------- analysis
info = extract_information(text)
category, top = (None, None)
if model is not None:
    category, top = predict_category(model, text)

if len(text.split()) < 30:
    st.warning("Very little text was found. If this is a scanned PDF, convert it to text first.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Predicted category", category or "-")
c2.metric("Skills found", len(info["skills"]))
c3.metric("Jobs found", len(info["jobs"]))
c4.metric("Degrees found", len(info["degrees"]))

tab_over, tab_jobs, tab_json, tab_text = st.tabs(["Overview", "Experience", "JSON", "Extracted text"])

with tab_over:
    left, right = st.columns(2)
    with left:
        st.subheader("Contact")
        st.write("**Emails:**", ", ".join(info["emails"]) or "-")
        st.write("**Phones:**", ", ".join(info["phones"]) or "-")
        st.write("**Links:**", ", ".join(info["links"]) or "-")
        st.subheader("Education")
        st.write("**Degrees:**", ", ".join(info["degrees"]) or "-")
        st.write("**Institutions:**", ", ".join(info["institutions"]) or "-")
    with right:
        st.subheader("Skills")
        st.write(", ".join(info["skills"]) or "No Skills section detected.")
        if top is not None:
            st.subheader("Category scores")
            st.bar_chart(top)
        st.caption("Sections detected: " + (", ".join(info["sections_found"]) or "none"))

with tab_jobs:
    if info["jobs"]:
        st.dataframe(pd.DataFrame(info["jobs"]), hide_index=True)
    else:
        st.write("No job entries with date ranges were detected.")

with tab_json:
    result = {**info, "predicted_category": category}
    st.json(result)
    st.download_button("Download JSON", json.dumps(result, indent=2, ensure_ascii=False),
                       file_name="cv_extraction.json", mime="application/json")

with tab_text:
    st.text(text[:6000] + ("\n..." if len(text) > 6000 else ""))
