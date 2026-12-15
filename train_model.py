
from pathlib import Path
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("data/processed/triage_dataset.csv")
MODEL_PATH = Path("model/istidrak_logreg_v1.joblib")
FEATURE_COLUMNS = [
    "delay_hours",
    "failed_delivery_attempts",
    "alternative_available",
]
TARGET_COLUMN = "priority_label"


def main() -> None:
    df = pd.read_csv(DATA_PATH).copy()

    df["alternative_available"] = df["alternative_available"].astype(int)
    y = (df[TARGET_COLUMN].str.strip().str.lower() == "high").astype(int)
    X = df[FEATURE_COLUMNS]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(random_state=42, max_iter=1000)),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["normal", "high"]))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print(f"\nSaved model artifact to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
