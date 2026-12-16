# Car Price Prediction

Streamlit app for a Lasso model that predicts car prices.

## Run locally

Put `Car_Price_Prediction.csv` next to these files, then:

```bash
pip install -r requirements.txt
python train.py          # creates model.joblib
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository and upload `app.py`, `train.py`, `requirements.txt`, `README.md` and `model.joblib`.
2. Sign in at https://share.streamlit.io with GitHub.
3. Create a new app, pick the repository and branch, set the main file to `app.py`.
4. In the advanced settings, choose the same Python version you used for training, then deploy.
