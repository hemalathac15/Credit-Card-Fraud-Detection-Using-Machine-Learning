import streamlit as st
import pandas as pd

from src.predict import predict_transaction


st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Card Fraud Detection System")

st.write(
    "Upload transaction data to identify potentially "
    "fraudulent credit card transactions."
)

st.info(
    "This is a machine learning demonstration, "
    "not a production banking fraud prevention system."
)

uploaded_file = st.file_uploader(
    "Upload transaction CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Transaction Data")
    st.dataframe(df.head())

    required_columns = [
        "Time", "Amount"
    ] + [f"V{i}" for i in range(1, 29)]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:

        st.error(
            f"Missing columns: {missing_columns}"
        )

    else:

        if df[required_columns].isnull().any().any():
            st.error("Please remove missing values before prediction.")

        else:

            if st.button("Detect Fraud"):

                results = []

                for _, row in df[required_columns].iterrows():

                    transaction = row.to_dict()

                    prediction = predict_transaction(
                        transaction
                    )

                    results.append(prediction)

                result_df = pd.DataFrame(results)

                final_df = pd.concat(
                    [
                        df.reset_index(drop=True),
                        result_df
                    ],
                    axis=1
                )

                st.subheader("Fraud Detection Results")

                st.dataframe(final_df)

                fraud_count = (
                    result_df["prediction"]
                    == "FRAUDULENT TRANSACTION"
                ).sum()

                legitimate_count = len(result_df) - fraud_count

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total Transactions",
                    len(result_df)
                )

                col2.metric(
                    "Fraud Detected",
                    int(fraud_count)
                )

                col3.metric(
                    "Legitimate",
                    int(legitimate_count)
                )

                st.subheader("Download Results")

                csv = final_df.to_csv(index=False)

                st.download_button(
                    "Download Prediction Report",
                    csv,
                    "fraud_detection_results.csv",
                    "text/csv"
                )
