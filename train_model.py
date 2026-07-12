import math
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "spam.csv"
MODEL_PATH = BASE_DIR / "spam_model.pkl.txt"
VECTORIZER_PATH = BASE_DIR / "vectorizer.pkl.txt"


def load_dataset():
    if DATASET_PATH.exists() and DATASET_PATH.stat().st_size > 0:
        return pd.read_csv(DATASET_PATH)

    rows = [
        ("Hi team, please review the quarterly report before noon.", "ham"),
        ("Congratulations! You have won a free vacation. Claim now.", "spam"),
        ("Can we meet tomorrow at 3 pm for the project update?", "ham"),
        ("Limited time offer: buy now and get 50% off today.", "spam"),
        ("Thanks for your purchase. Your receipt is attached.", "ham"),
        ("Urgent! Your bank account needs verification immediately.", "spam"),
        ("Please share the presentation slides before the meeting.", "ham"),
        ("Click here to unlock exclusive prizes and cashback.", "spam"),
        ("The weather looks nice this weekend. Let's go hiking.", "ham"),
        ("Win cash prizes by entering this simple survey now.", "spam"),
        ("I will send the invoice after lunch.", "ham"),
        ("Free money transfer with no fees! Sign up today.", "spam"),
    ]
    dataset = pd.DataFrame(rows, columns=["message", "label"])
    dataset.to_csv(DATASET_PATH, index=False)
    return dataset


def train_model():
    df = load_dataset()
    X = df["message"].fillna("")
    y = df["label"].map({"spam": 1, "ham": 0})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)

    model = LinearSVC(class_weight="balanced")
    model.fit(X_train_tfidf, y_train)

    X_test_tfidf = vectorizer.transform(X_test)
    predictions = model.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, predictions)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    return model, vectorizer, float(accuracy)


def load_or_train():
    if MODEL_PATH.exists() and VECTORIZER_PATH.exists():
        return joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH)
    return train_model()[:2]


def predict_message(message, model=None, vectorizer=None):
    if model is None or vectorizer is None:
        model, vectorizer = load_or_train()

    transformed = vectorizer.transform([message])
    prediction = int(model.predict(transformed)[0])
    score = float(model.decision_function(transformed)[0])
    confidence = 1 / (1 + math.exp(-score))
    label = "spam" if prediction == 1 else "ham"
    return label, float(confidence)


if __name__ == "__main__":
    train_model()
    print("Training complete")
