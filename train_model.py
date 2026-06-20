"""
train_model.py
Trains a simple RandomForestClassifier on the Iris dataset and saves it
to app/model.joblib. Run this once before building the Docker image
(the trained artifact is committed to the repo so the API doesn't need
to retrain on every container start).
"""

import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

RANDOM_STATE = 42

def main():
    data = load_iris()
    X, y = data.data, data.target
    target_names = list(data.target_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    clf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
    clf.fit(X_train, y_train)

    acc = accuracy_score(y_test, clf.predict(X_test))
    print(f"Test accuracy: {acc:.4f}")

    artifact = {
        "model": clf,
        "feature_names": list(data.feature_names),
        "target_names": target_names,
    }
    joblib.dump(artifact, "app/model.joblib")
    print("Saved model to app/model.joblib")


if __name__ == "__main__":
    main()
