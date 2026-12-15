import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Find the main project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset location
DATA_PATH = BASE_DIR / "dataset" / "creditcard.csv"


def load_data():

    # Check if dataset exists
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATA_PATH}"
        )

    # Load dataset
    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded successfully!")
    print("Dataset shape:", df.shape)

    # Check missing values
    print("Missing values:", df.isnull().sum().sum())

    # Separate features and target
    X = df.drop("Class", axis=1)
    y = df["Class"]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("Training data:", X_train.shape)
    print("Testing data:", X_test.shape)

    return X_train, X_test, y_train, y_test
