from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "model.joblib"

st.set_page_config(page_title="Car Price Prediction", page_icon="🚗")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("🚗 Car Price Prediction")

if not MODEL_PATH.exists():
    st.error("model.joblib not found. Run `python train.py` first.")
    st.stop()

bundle = load_model()
options, ranges = bundle["options"], bundle["ranges"]

with st.form("car_form"):
    left, right = st.columns(2)

    make = left.selectbox("Make", options["Make"])
    model = right.selectbox("Model", options["Model"])
    fuel_type = left.selectbox("Fuel Type", options["Fuel Type"])
    transmission = right.selectbox("Transmission", options["Transmission"])

    year_min, year_max = ranges["Year"]
    year = left.number_input("Year", int(year_min), int(year_max), int(year_max))

    engine_min, engine_max = ranges["Engine Size"]
    engine_size = right.number_input(
        "Engine Size", float(engine_min), float(engine_max), float(engine_min), step=0.1
    )

    mileage = st.number_input("Mileage", 0, int(ranges["Mileage"][1]), 50_000, step=1_000)

    submitted = st.form_submit_button("Predict price")

if submitted:
    car = pd.DataFrame([{
        "Make": make,
        "Model": model,
        "Fuel Type": fuel_type,
        "Transmission": transmission,
        "Year": year,
        "Engine Size": engine_size,
        "Mileage": mileage,
    }])
    price = bundle["pipeline"].predict(car)[0]
    st.success(f"Predicted price: ${price:,.2f}")
    st.caption(f"Average error on test data: about ${bundle['metrics']['MAE']:,.0f}")
