import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

DATA_PATH = os.getenv("DATA_PATH", "data/processed/loan_processed.csv")
TARGET_COL = os.getenv("TARGET_COL", "loan_approved")
MODEL_OUT = os.getenv("MODEL_OUT", "models/baseline_logreg.joblib")

#B2-----------------------------------------------------------------------------------------------------------

def main():
    df = pd.read_csv(DATA_PATH)

    if TARGET_COL not in df.columns:
        raise ValueError(f"Target Column '{TARGET_COL}' Not Found. Columns: {list(df.columns)}")
    
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    if y.isna().any():
        raise ValueError("Check preprocessing as target column contains NaN values")
    y = y.astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
])

#B3-----------------------------------------------------------------------------------------------------------

    model.fit(X_train, y_train)

#B4-----------------------------------------------------------------------------------------------------------

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test,y_pred,zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print("BASELINE LOGISTIC REGRESSION:")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Recall : {rec:.4f}")
    print(f"F1 Score : {f1:.4f}\n")

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    joblib.dump(model, MODEL_OUT)
    print(f"\nSaved Model to: {MODEL_OUT}")

if __name__ == "__main__":
    main()
