# CV Information Extractor (Streamlit)

Upload a CV (PDF / DOCX / TXT) and get structured data: skills, job titles + dates, degrees,
institutions, emails, phones, links, and a predicted job category.

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit app |
| `extractor.py` | Section-based CV information extractor |
| `model_utils.py` | Feature builder + model definition shared by training and the app |
| `train_model.py` | Trains the category model -> `cv_category_model.joblib` |
| `requirements.txt` | Dependencies for Streamlit Cloud |

## 1. Get the model file (needed for the "Predicted category" part)
Pick one:

**A. From your Colab notebook** (`CV_Extractor_high_accuracy.ipynb`): it already saves `cv_category_model.joblib`.
Download it from the Colab file browser and put it next to `app.py`.

**B. Train it here**
```bash
pip install datasets scikit-learn pandas joblib
python train_model.py            # prints dev accuracy, saves cv_category_model.joblib
```

> The model is a pickle, so **use the same scikit-learn version** where you train and where you run.
> Check with `python -c "import sklearn; print(sklearn.__version__)"` (or in Colab) and put
> `scikit-learn==<that version>` in `requirements.txt`.
> Without the model file the app still works - it just skips the category.

## 2. Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 3. Put it on GitHub
```bash
git init
git add .
git commit -m "CV Information Extractor Streamlit app"
git branch -M main
git remote add origin https://github.com/<your-username>/cv-extractor-app.git
git push -u origin main
```
(Create the empty repo `cv-extractor-app` on github.com first. The model file is usually 20-40 MB, fine for GitHub's 100 MB limit.)

## 4. Deploy free on Streamlit Community Cloud
1. Go to https://share.streamlit.io and sign in with GitHub.
2. **Create app** -> choose your repo, branch `main`, main file `app.py`.
3. **Deploy**. You get a public URL to put in your report/CV.

## Limits
Rule-based extraction: depends on standard section headings; CVs with columns/tables or in other languages may be partly missed. Scanned (image) PDFs are not supported.
