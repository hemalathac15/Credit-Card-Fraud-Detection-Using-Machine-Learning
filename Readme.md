# Credit Card Fraud Detection Using Machine Learning

## Project Overview
This project focuses on detecting fraudulent credit card transactions using Machine Learning techniques. It analyzes transaction data and classifies transactions as legitimate or fraudulent.

The project uses the Credit Card Fraud Detection dataset from Kaggle and applies SMOTE to handle class imbalance.

## Objectives
- Analyze credit card transaction data.
- Handle imbalanced datasets using SMOTE.
- Train and compare multiple machine learning models.
- Evaluate model performance using classification metrics.
- Identify fraudulent transactions accurately.

## Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Imbalanced-learn
- XGBoost
- Joblib
- Jupyter Notebook

## Machine Learning Models
1. Logistic Regression
2. Random Forest
3. XGBoost

## Model Performance

| Model | Accuracy | Precision | Recall | F1 Score | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 97.42% | 5.80% | 91.84% | 0.109 | 0.725 |
| Random Forest | 99.83% | 50.62% | 83.67% | 0.631 | 0.815 |
| XGBoost | 99.49% | 23.90% | 88.78% | 0.377 | 0.843 |

XGBoost achieved the highest PR-AUC and was selected by the training script as the best model.

## Dataset
Credit Card Fraud Detection Dataset – Kaggle.

The dataset contains 284,807 transactions with 492 fraudulent transactions.

Dataset features include:
- Time
- Amount
- V1–V28 (anonymized features)
- Class (0 = Legitimate, 1 = Fraud)

Dataset link:
https://www.kaggle.com/code/devahuja2808/credit-card-fraud-detectiont/input

## Project Structure

```text
credit-card-fraud-detection/
│
├── dataset/
│   └── creditcard.csv
│
├── notebooks/
│   └── fraud_detection.ipynb
│
├── models/
│   ├── fraud_model.pkl
│   └── best_model_name.txt
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── train.py
│   └── predict.py
│
├── app.py
├── requirements.txt
└── README.md
```

## Installation

1. Clone the repository:

```bash
git clone https://github.com/hemalathac15/credit-card-fraud-detection.git
```

2. Navigate to the project folder:

```bash
cd credit-card-fraud-detection
```

3. Create a virtual environment:

```bash
python -m venv .venv
```

4. Activate the environment (Windows):

```bash
.venv\Scripts\activate
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

6. Download the Kaggle dataset and place `creditcard.csv` inside the `dataset` folder.

7. Train the models:

```bash
python src/train.py
```

## Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- PR-AUC
- Confusion Matrix

## Future Enhancements
- Threshold optimization.
- Real-time fraud detection simulation.
- Interactive Streamlit dashboard.
- Improved fraud detection with reduced false positives.

## Author
Hemalatha C.

Generative AI & Python Developer