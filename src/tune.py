import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

DATA_PATH = os.getenv("DATA_PATH", "data/processed/loan_processed.csv")
TARGET_COL = os.getenv("TARGET_COL", "loan_approved")
MODEL_OUT = os.getenv("MODEL_OUT", "models/tuned_logreg.joblib")

def main():

    df = pd.read_csv(DATA_PATH)

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    pipe = Pipeline(steps=[
        ("Scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=5000,
            class_weight="balanced",
            random_state=42
        ))
    ])

#B5--------------------------------------------------------------------------------------------------------

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42 )
    cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1")
    print("Cross-Validation:")
    print("\n")
    print(f"F1 Scores: {cv_f1}")
    print(f"Mean F1: {cv_f1.mean():.4f}")
    print(f"Std F1: {cv_f1.std():.4f}")
    print("\n")

#B6--------------------------------------------------------------------------------------------------------

    param_grid = {
        "clf__C": [0.01, 0.1, 1, 10, 100],
        "clf__penalty": ["l2"],
        "clf__solver": ["lbfgs", "liblinear"],
    }

    grid = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        verbose=1
    )

    grid.fit(X_train, y_train)

    print("Best Hyperparameters:")
    print(grid.best_params_)
    print(f"Best CV F1: {grid.best_score_:.4f}\n")

    best_model = grid.best_estimator_

    y_pred = best_model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test,y_pred,zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print("Tuned Logistic Regression:")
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
    joblib.dump(best_model, MODEL_OUT)
    print(f"\nSaved Model to: {MODEL_OUT}")

if __name__ == "__main__":
    main()