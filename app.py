import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="World Happiness Clustering",
    layout="wide"
)

st.title("World Happiness Report Clustering")

model = joblib.load("model/gmm_model.pkl")
scaler = joblib.load("model/scaler.pkl")

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        st.subheader("Dataset Preview")
        st.dataframe(df.head())

        features = [
            'Score',
            'GDP per capita',
            'Social support',
            'Healthy life expectancy',
            'Freedom to make life choices',
            'Generosity',
            'Perceptions of corruption'
        ]

        X = df[features]

        X_scaled = scaler.transform(X)

        clusters = model.predict(X_scaled)

        result = df.copy()
        result["Cluster"] = clusters

        st.subheader("Clustered Dataset")
        st.dataframe(result)

        st.subheader("Cluster Distribution")
        st.bar_chart(
            result["Cluster"].value_counts()
        )

        csv = result.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Results",
            csv,
            "clustered_output.csv",
            "text/csv"
        )

    except Exception as e:
        st.error(f"Error: {e}")