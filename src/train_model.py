# src/train_model.py
import pandas as pd
import re
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
data = pd.read_csv("data/spam.csv", encoding='latin-1')[['v1', 'v2']]
data.columns = ['label', 'text']

# Convert labels to numeric
data['label_num'] = data['label'].map({'ham': 0, 'spam': 1})

# Clean text function
def clean_text(text):
    text = re.sub(r'\W', ' ', text)   # Remove special chars
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    return text

data['clean_text'] = data['text'].apply(clean_text)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    data['clean_text'], data['label_num'], test_size=0.2, random_state=42)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(max_features=3000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Train Model
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# Evaluate Model
y_pred = model.predict(X_test_tfidf)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Save model and vectorizer
with open("models/spam_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("models/vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("\n✅ Model and Vectorizer saved successfully!")
