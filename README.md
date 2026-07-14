# Supply Chain Fraud Detector — Deployment Guide

A Streamlit web app version of your `Supply_Chain_Tracking_System.ipynb` notebook.
Users fill a form with transaction details and get a fraud-risk prediction instantly.

## Files
- `train_model.py` — cleans the dataset, trains the RandomForest model, saves `model.pkl`, `encoders.pkl`, `feature_columns.pkl`
- `app.py` — the Streamlit web app (loads the saved model and serves the form)
- `trust_chain_dataset.csv` — your dataset
- `requirements.txt` — Python packages needed
- `model.pkl`, `encoders.pkl`, `feature_columns.pkl` — already generated, ready to deploy

> Note: current model accuracy is ~50% (basically random) — this dataset looks
> synthetic/randomly generated, so the features don't strongly predict fraud.
> The app still works end-to-end; if you get a "real" dataset later, just
> re-run `python train_model.py` to retrain with better data.

## Run locally (test before deploying)
```bash
pip install -r requirements.txt
streamlit run app.py
```
Open the URL shown in the terminal (usually http://localhost:8501).

## Deploy for free — Streamlit Community Cloud (easiest)

1. **GitHub par upload karo**
   - GitHub.com par navu repository banavo (e.g. `supply-chain-fraud-detector`)
   - Aa folder ni badhi files (`app.py`, `train_model.py`, `requirements.txt`,
     `trust_chain_dataset.csv`, `model.pkl`, `encoders.pkl`, `feature_columns.pkl`)
     e repo ma upload/push karo

2. **Streamlit Cloud par deploy karo**
   - https://share.streamlit.io par jao ane GitHub account thi login karo
   - "New app" click karo
   - Apnu repository, branch (`main`), ane main file (`app.py`) select karo
   - "Deploy" click karo

3. Bas — 1-2 minute ma live URL mali jashe jem k
   `https://your-app-name.streamlit.app` je kai pan sathe share kari shakay.

## Alternative: Deploy on Render / Railway / Hugging Face Spaces
Same files kaam aave chhe. Hugging Face Spaces par:
- New Space banavo, SDK = "Streamlit" select karo
- Aa files upload karo (`app.py` root ma hovu joiye)
- Auto build ane deploy thai jashe

## Retraining later
If you get better/real transaction data, replace `trust_chain_dataset.csv` and run:
```bash
python train_model.py
```
This regenerates `model.pkl`, `encoders.pkl`, `feature_columns.pkl` — just re-upload
these 3 files (or push to GitHub) and the deployed app auto-picks up the new model.
