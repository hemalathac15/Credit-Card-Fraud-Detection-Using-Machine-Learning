
import os
import joblib
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

from xgboost import XGBClassifier

from preprocessing import load_data


# =====================================
# 1. LOAD DATASET
# =====================================

X_train, X_test, y_train, y_test = load_data()

print("\nDataset loaded successfully!")


# =====================================
# 2. PREPROCESSING
# =====================================

preprocessor = ColumnTransformer(
    transformers=[
        ("scaler", StandardScaler(), ["Time", "Amount"])
    ],
    remainder="passthrough"
)


# =====================================
# 3. DEFINE MODELS
# =====================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        scale_pos_weight=1,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
}


# =====================================
# 4. TRAIN AND EVALUATE MODELS
# =====================================

results = []
trained_models = {}

for name, classifier in models.items():

    print("\n================================")
    print("Training:", name)
    print("================================")

    pipeline = Pipeline(steps=[

        ("preprocessing", preprocessor),

        ("smote", SMOTE(random_state=42)),

        ("classifier", classifier)

    ])

    # Train model
    pipeline.fit(X_train, y_train)

    # Predictions
    y_pred = pipeline.predict(X_test)

    y_prob = pipeline.predict_proba(X_test)[:, 1]

    # Evaluation
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(y_test, y_pred)

    f1 = f1_score(y_test, y_pred)

    roc_auc = roc_auc_score(y_test, y_prob)

    pr_auc = average_precision_score(y_test, y_prob)

    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)
    print("ROC-AUC:", roc_auc)
    print("PR-AUC:", pr_auc)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(
        y_test, y_pred, zero_division=0
    ))

    results.append({

        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc

    })

    trained_models[name] = pipeline


# =====================================
# 5. COMPARE MODEL PERFORMANCE
# =====================================

results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")

print(
    results_df.sort_values(
        by="PR-AUC",
        ascending=False
    ).to_string(index=False)
)


# =====================================
# 6. SELECT BEST MODEL
# =====================================

best_model_name = results_df.loc[
    results_df["PR-AUC"].idxmax(),
    "Model"
]

best_model = trained_models[best_model_name]

print("\nBest Model:", best_model_name)


# =====================================
# 7. SAVE BEST MODEL
# =====================================

os.makedirs("models", exist_ok=True)

joblib.dump(
    best_model,
    "models/fraud_model.pkl"
)

# Save model name
with open("models/best_model_name.txt", "w") as file:
    file.write(best_model_name)

print("\nBest model saved successfully!")
print("Location: models/fraud_model.pkl")
