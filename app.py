import os
import joblib
import streamlit as st
import pandas as pd


st.set_page_config(page_title="Sales Prediction", page_icon=":bar_chart:", layout="centered")

st.write("Enter the details of TV, Radio, and Newspaper advertising budgets to predict sales.")

model = joblib.load('models/linear_regression_model.pkl')

tv_budget = st.number_input("TV Advertising Budget", min_value=0.0, step=0.1)
radio_budget = st.number_input("Radio Advertising Budget", min_value=0.0, step=0.1)
newspaper_budget = st.number_input("Newspaper Advertising Budget", min_value=0.0, step=0.1)

if st.button("Predict Sales"):
    input_data = pd.DataFrame([[tv_budget, radio_budget, newspaper_budget]], columns=['TV', 'Radio', 'Newspaper'])
    predicted_sales = model.predict(input_data)[0]
    st.success(f"Predicted Sales: {predicted_sales:.2f}")