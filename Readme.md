# Credit Card Fraud Detection System

A machine learning-based Credit Card Fraud Detection system built using Python, Scikit-learn, and XGBoost. Implements SMOTE to handle imbalanced transaction data and compares Logistic Regression, Random Forest, and XGBoost models to identify fraudulent transactions. Achieved 99.49% accuracy and 0.843 PR-AUC with XGBoost.

> **Disclaimer:** This is a machine learning demonstration, not a production banking fraud prevention system.

## Tech Stack & Highlights

* **Core Technologies:** Python, Scikit-learn, XGBoost, Streamlit
* **Class Imbalance Handling:** SMOTE (Synthetic Minority Over-sampling Technique)
* **Dataset & Split:** 284,807 transactions with 31 columns and 0 missing values, split into 227,845 training rows (30 features) and 56,962 testing rows (30 features)
* **Interactive Web App:** Streamlit interface (`app.py`) for uploading transaction CSV files (`Time`, `V1`–`V28`, `Amount`, etc.) and inspecting transaction records and fraud predictions

## Project Structure

```text
credit card fraud detection/
├── app.py
├── models/
│   └── fraud_model.pkl
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   └── predict.py
└── venv/
```[cite: 1, 2]

## Setup & Usage

1. **Activate the virtual environment** (in PowerShell on Windows):

   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
   .\venv\Scripts\Activate.ps1

1. Run pipeline scripts as needed (from the project root):
python src/preprocessing.py
python src/train.py
python src/predict.py
2. Launch the Streamlit web app:
streamlit run app.py

Model Evaluation Results (Test Set: 56,962 rows, 98 fraud cases)
Model	                 Accuracy	Precision	Recall	F1 Score	ROC-AUC	PR-AUC	Confusion Matrix ([[TN, FP], [FN, TP]])
XGBoost (Best Model)	0.994944	0.239011	0.887755	0.376623	0.977525	0.843070	[[56587, 277], [11, 87]]
Random Forest	        0.998315	0.506173	0.836735	0.630769	0.981923	0.814548	[[56784, 80], [16, 82]]
Logistic Regression	  0.974211	0.058027	0.918367	0.109157	0.969863	0.724914	[[55403, 1461], [8, 90]]

Selected Best Model: XGBoost (highest PR-AUC at 0.843070), saved to models/fraud_model.pkl.[cite: 2]
