# AEGIS – Streamlit prototype

A Streamlit-only prototype of the AEGIS health insurance medical-cost estimation project.

## Run locally

1. Install Python 3.10 or newer.
2. Extract this ZIP.
3. Open a terminal in the extracted `aegis_streamlit` folder.
4. Run:

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud

1. Create a GitHub repository and upload `app.py`, `requirements.txt`, and this README.
2. Visit https://share.streamlit.io/ and sign in with GitHub.
3. Choose **Create app**, select your repository and branch, and set the main file path to `app.py`.
4. Deploy.
5. Open the deployed app and upload your `insurance.csv` using the sidebar uploader.

## Dataset

The app expects a CSV containing these exact columns:

`age, sex, bmi, children, smoker, region, charges`

The commonly used Kaggle Medical Cost Personal Dataset has this structure:
https://www.kaggle.com/datasets/mirichoi0218/insurance

The CSV is not bundled because it was not included with the supplied project report. The app trains its own Gradient Boosting pipeline from the uploaded dataset each session.

## Included features

- Gradient Boosting regression pipeline
- Numerical scaling and categorical one-hot encoding
- Input validation
- Individual annual medical-expense estimate
- Two-profile comparison
- Dataset and model analytics
- Actual-vs-predicted visualization

## Important limitation

The model predicts the `charges` field (historical medical expenses). It does not calculate an actual insurance company's premium, quote, or underwriting decision. The output is for academic demonstration only.
