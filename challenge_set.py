import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

train_data = pd.read_csv("data/train_reviews.csv")

X_train = train_data["review"]
y_train = train_data["sentiment"]

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=10000
)

X_train_vectorized = vectorizer.fit_transform(X_train)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_vectorized, y_train)

challenge_reviews = [
    # Negation
    ("The movie was not enjoyable at all.", "negative", "Negation"),
    ("I did not like the acting or the story.", "negative", "Negation"),
    ("This was not a bad movie.", "positive", "Negation"),
    ("I wouldn't say this film was terrible.", "positive", "Negation"),
    ("The ending was not disappointing.", "positive", "Negation"),

    # Sarcasm
    ("Oh wonderful, another movie that wasted two hours of my life.", "negative", "Sarcasm"),
    ("Fantastic acting if you enjoy watching cardboard.", "negative", "Sarcasm"),
    ("What a brilliant film, I nearly fell asleep five times.", "negative", "Sarcasm"),
    ("Absolutely amazing, I hated every minute of it.", "negative", "Sarcasm"),
    ("A masterpiece of boredom from beginning to end.", "negative", "Sarcasm"),

    # Mixed sentiment
    ("The cinematography was beautiful, but the acting was awful.", "negative", "Mixed sentiment"),
    ("The story was boring, but the soundtrack was excellent.", "negative", "Mixed sentiment"),
    ("The acting was great, although the ending was terrible.", "negative", "Mixed sentiment"),
    ("The movie looked amazing and had a fantastic soundtrack.", "positive", "Mixed sentiment"),
    ("The plot was interesting, but the characters were annoying.", "negative", "Mixed sentiment"),

    # Intensity
    ("The movie was fine.", "positive", "Intensity"),
    ("The movie was pretty good.", "positive", "Intensity"),
    ("The movie was very good and enjoyable.", "positive", "Intensity"),
    ("The movie was absolutely fantastic.", "positive", "Intensity"),
    ("The movie was extraordinary and one of the best ever made.", "positive", "Intensity"),

    # Domain shift
    ("The restaurant served delicious food and excellent desserts.", "positive", "Domain shift"),
    ("The burger was cold and tasted terrible.", "negative", "Domain shift"),
    ("This phone has an amazing camera and battery life.", "positive", "Domain shift"),
    ("The headphones broke after one day and sounded awful.", "negative", "Domain shift"),
    ("The hotel room was clean, comfortable, and wonderful.", "positive", "Domain shift")
]

texts = [item[0] for item in challenge_reviews]
actual_labels = [item[1] for item in challenge_reviews]
categories = [item[2] for item in challenge_reviews]

challenge_vectorized = vectorizer.transform(texts)

predictions = model.predict(challenge_vectorized)

print("\nCHALLENGE SET RESULTS")
print("=" * 50)

for i in range(len(challenge_reviews)):
    print(f"\nCategory: {categories[i]}")
    print(f"Review: {texts[i]}")
    print(f"Actual: {actual_labels[i]}")
    print(f"Predicted: {predictions[i]}")
    print(f"Correct: {actual_labels[i] == predictions[i]}")

results = pd.DataFrame({
    "Category": categories,
    "Actual": actual_labels,
    "Predicted": predictions
})

print("\n\nACCURACY BY CATEGORY")
print("=" * 50)

for category in results["Category"].unique():
    category_results = results[results["Category"] == category]
    accuracy = (
        category_results["Actual"] == category_results["Predicted"]
    ).mean()

    print(f"{category}: {accuracy * 100:.2f}% "
          f"({(category_results['Actual'] == category_results['Predicted']).sum()}/5)")

overall_accuracy = (
    results["Actual"] == results["Predicted"]
).mean()

print(f"\nOverall Challenge Accuracy: {overall_accuracy * 100:.2f}%")
