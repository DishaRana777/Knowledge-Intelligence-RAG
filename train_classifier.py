
import os
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

training_data = [
    ("What is a Python variable?", 1),
    ("How do I assign a value to a variable?", 1),
    ("What are Python expressions?", 1),
    ("How do I write a Python function?", 1),
    ("What is a Python statement?", 1),
    ("How does a while loop work?", 1),
    ("What are Python operators?", 1),
    ("How do I use strings in Python?", 1),
    ("What is recursion in Python?", 1),
    ("How do I define a class?", 1),
    ("What is a list in Python?", 1),
    ("How does a for loop work?", 1),
    ("What are Python keywords?", 1),
    ("How do I use conditional statements?", 1),
    ("What is a function parameter?", 1),

    ("Who won the FIFA World Cup?", 0),
    ("What is the capital of Japan?", 0),
    ("How does photosynthesis work?", 0),
    ("Who is the president of the United States?", 0),
    ("What is the weather today?", 0),
    ("How do airplanes fly?", 0),
    ("What is the human digestive system?", 0),
    ("Who invented the telephone?", 0),
    ("What is the stock market?", 0),
    ("How do I cook pasta?", 0),
    ("What is the distance between Earth and Mars?", 0),
    ("Who wrote Romeo and Juliet?", 0),
    ("How do volcanoes erupt?", 0),
    ("What are the symptoms of flu?", 0),
    ("When was the Taj Mahal built?", 0)
]


def train_classifier():

    X = [item[0] for item in training_data]
    y = [item[1] for item in training_data]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english"
    )

    X_train_vectors = vectorizer.fit_transform(X_train)
    X_test_vectors = vectorizer.transform(X_test)

    classifier = LogisticRegression(random_state=42)
    classifier.fit(X_train_vectors, y_train)

    predictions = classifier.predict(X_test_vectors)

    print("Training examples:", len(X_train))
    print("Testing examples:", len(X_test))
    print("Accuracy:", accuracy_score(y_test, predictions))
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    # Update classifier components in existing artifacts
    artifact_path = os.path.join(
        PROJECT_DIR, "rag_artifacts.pkl"
    )

    with open(artifact_path, "rb") as f:
        artifacts = pickle.load(f)

    artifacts["vectorizer"] = vectorizer
    artifacts["classifier"] = classifier

    with open(artifact_path, "wb") as f:
        pickle.dump(artifacts, f)

    print("\nClassifier saved in rag_artifacts.pkl")


if __name__ == "__main__":
    train_classifier()
