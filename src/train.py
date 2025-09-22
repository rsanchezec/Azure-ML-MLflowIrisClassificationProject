import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np
import joblib
import os

def main():
    X, y = load_iris(return_X_y=True, as_frame=False)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    mlflow.sklearn.autolog(log_models=False)

    with mlflow.start_run() as run:
        clf = RandomForestClassifier(n_estimators=200, random_state=42)
        clf.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, clf.predict(X_te))

        # Save model to outputs directory (Azure ML automatically captures this)
        os.makedirs("outputs", exist_ok=True)
        joblib.dump(clf, "outputs/model.pkl")
        
        # Log accuracy metric
        mlflow.log_metric("accuracy", acc)

        print(f"Accuracy test: {acc:.4f}")
        print(f"Run ID: {run.info.run_id}")

if __name__ == "__main__":
    main()
