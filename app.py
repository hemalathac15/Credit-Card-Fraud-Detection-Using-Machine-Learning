
import streamlit as st
import pandas as pd

from src.predict import predict_transactions, FEATURE_COLUMNS

# Page configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# Application title
st.title("💳 Credit Card Fraud Detection System")

st.write(
    "Upload transaction data to identify potentially "
    "fraudulent credit card transactions."
)

st.info(
    "This is a machine learning demonstration, "
    "not a production banking fraud prevention system."
)

st.divider()

# Upload CSV
uploaded_file = st.file_uploader(
    "Upload transaction CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        st.success("Dataset uploaded successfully!")

        # Dataset information
        st.subheader("Dataset Information")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Transactions", len(df))
        col2.metric("Total Features", len(df.columns))
        col3.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )

        # Display uploaded data
        st.subheader("Uploaded Transaction Data")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        # Validate columns
        missing_columns = [
            col for col in FEATURE_COLUMNS
            if col not in df.columns
        ]

        if missing_columns:

            st.error(
                f"Missing required columns: {missing_columns}"
            )

        else:

            # Validate feature data
            feature_data = df[FEATURE_COLUMNS].apply(
                pd.to_numeric,
                errors="coerce"
            )

            if feature_data.isnull().any().any():

                st.error(
                    "Dataset contains missing or invalid feature values."
                )

            else:

                st.success(
                    "All required transaction features are available."
                )

                # Fraud detection button
                if st.button(
                    "🔍 Detect Fraud",
                    type="primary",
                    use_container_width=True
                ):

                    with st.spinner(
                        "Analyzing transactions..."
                    ):

                        try:

                            # Batch prediction
                            result_df = predict_transactions(df)

                            # Combine original data and results
                            final_df = pd.concat(
                                [
                                    df.reset_index(drop=True),
                                    result_df.reset_index(drop=True)
                                ],
                                axis=1
                            )

                            # Calculate results
                            fraud_count = (
                                result_df["prediction"]
                                == "FRAUDULENT TRANSACTION"
                            ).sum()

                            legitimate_count = (
                                len(result_df) - fraud_count
                            )

                            fraud_percentage = (
                                fraud_count / len(result_df) * 100
                                if len(result_df) > 0
                                else 0
                            )

                            st.success(
                                "Fraud detection completed successfully!"
                            )

                            # Results summary
                            st.subheader(
                                "📊 Fraud Detection Summary"
                            )

                            col1, col2, col3 = st.columns(3)

                            col1.metric(
                                "Total Transactions",
                                f"{len(result_df):,}"
                            )

                            col2.metric(
                                "Fraud Detected",
                                f"{fraud_count:,}"
                            )

                            col3.metric(
                                "Legitimate Transactions",
                                f"{legitimate_count:,}"
                            )

                            st.metric(
                                "Fraud Percentage",
                                f"{fraud_percentage:.2f}%"
                            )

                            # Prediction results
                            st.subheader(
                                "🔎 Transaction Prediction Results"
                            )

                            st.dataframe(
                                final_df,
                                use_container_width=True
                            )

                            # Fraudulent transactions
                            st.subheader(
                                "🚨 Fraudulent Transactions"
                            )

                            fraud_df = final_df[
                                final_df["prediction"]
                                == "FRAUDULENT TRANSACTION"
                            ]

                            if not fraud_df.empty:

                                st.dataframe(
                                    fraud_df,
                                    use_container_width=True
                                )

                            else:

                                st.success(
                                    "No fraudulent transactions detected."
                                )

                            # Download report
                            st.subheader(
                                "📥 Download Prediction Report"
                            )

                            csv = final_df.to_csv(
                                index=False
                            ).encode("utf-8")

                            st.download_button(
                                label="Download CSV Report",
                                data=csv,
                                file_name="fraud_detection_results.csv",
                                mime="text/csv",
                                use_container_width=True
                            )

                        except Exception as e:

                            st.error(
                                f"Prediction Error: {str(e)}"
                            )

    except Exception as e:

        st.error(
            f"Unable to read CSV file: {str(e)}"
        )
