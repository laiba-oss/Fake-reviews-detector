import pandas as pd
import pickle
from preprocess import clean_text
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("data/reviews.csv")

# Clean text
df['cleaned'] = df['reviewText'].apply(clean_text)

# Create label from rating
# overall <= 2  → Fake (1)
# overall >= 4  → Genuine (0)
df = df[df['overall'] != 3]  # neutral reviews remove
df['label'] = df['overall'].apply(lambda x: 1 if x <= 2 else 0)

X = df['cleaned']
y = df['label']

# TF-IDF
tfidf = TfidfVectorizer(max_features=5000)
X_vector = tfidf.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_vector, y, test_size=0.2, random_state=42
)

# Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Evaluation
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))

# Save model
pickle.dump(model, open("model/fake_review_model.pkl", "wb"))
pickle.dump(tfidf, open("model/tfidf.pkl", "wb"))

print("✅ Model trained successfully")
