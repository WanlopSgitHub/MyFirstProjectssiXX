# app.py

import streamlit as st
import pandas as pd
from joblib import load

model = load("best_model.joblib")#best_model.pkl

st.title("🔍 Predict Output from 15 Features")
st.write("อัปโหลด CSV หรือกรอกค่าทีละตัว")

uploaded_file = st.file_uploader("📁 Upload CSV (15 features)", type=["csv"])

if uploaded_file:
    df_input = pd.read_csv(uploaded_file)
    prediction = model.predict(df_input)
    df_input["Predicted Y"] = prediction
    st.dataframe(df_input)

    csv = df_input.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Prediction CSV", csv, "predicted.csv", "text/csv")

else:
    st.write("🧾 กรอกค่าทีละ feature")
    input_data = {f"X{i}": st.number_input(f"Feature {i}", value=0.0) for i in range(1, 16)}

    if st.button("Predict"):
        df = pd.DataFrame([input_data])
        prediction = model.predict(df)[0]
        st.success(f"🎯 Predicted Y: {prediction:.4f}")
