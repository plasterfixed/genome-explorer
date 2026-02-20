import streamlit as st
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Title
st.title("Genome Explorer")

# Upload CSV of genome data
uploaded_file = st.file_uploader("Upload your genome CSV", type="csv")
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader("Raw Data")
    st.dataframe(df)

    # Normalize numeric columns
    numeric_cols = df.select_dtypes(include=["float64", "int64"]).columns
    if len(numeric_cols) > 0:
        scaler = MinMaxScaler()
        df[numeric_cols] = scaler.fit_transform(df[numeric_cols])
        st.subheader("Normalized Data")
        st.dataframe(df)

    # Summary stats
    st.subheader("Summary Statistics")
    st.write(df.describe())
else:
    st.info("Please upload a CSV file to explore your genome data.")
