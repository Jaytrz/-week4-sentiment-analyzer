import nltk
import pandas as pd
from nltk.corpus import movie_reviews
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import os

nltk.download("movie_reviews", quiet=True)

reviews = []

for file_id in movie_reviews.fileids():
    text = movie_reviews.raw(file_id)

    if file_id.startswith("pos"):
        sentiment = "positive"
    else:
        sentiment = "negative"

    reviews.append({
        "review": text,
        "sentiment": sentiment
    })

df = pd.DataFrame(reviews)

train_data, test_data = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["sentiment"]
)

os.makedirs("data", exist_ok=True)
train_data.to_csv("data/train_reviews.csv", index=False)
test_data.to_csv("data/test_reviews.csv", index=False)

print("Dataset Class Counts:")
print(df["sentiment"].value_counts())

print("\nTraining examples:", len(train_data))
print("Testing examples:", len(test_data))

X_train = train_data["review"]
X_test = test_data["review"]

y_train = train_data["sentiment"]
y_test = test_data["sentiment"]

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=10000
)

X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_vectorized, y_train)

predictions = model.predict(X_test_vectorized)

accuracy = accuracy_score(y_test, predictions)
matrix = confusion_matrix(
    y_test,
    predictions,
    labels=["negative", "positive"]
)

print("\nMODEL RESULTS")
print("------------------------")
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nConfusion Matrix:")
print(matrix)

print("\nClassification Report:")
print(classification_report(y_test, predictions))

