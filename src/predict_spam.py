# src/predict_spam.py
import pickle

# Load model and vectorizer
model = pickle.load(open("models/spam_model.pkl", "rb"))
vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))

def predict_message(message):
    message_vec = vectorizer.transform([message])
    prediction = model.predict(message_vec)[0]
    return "🚫 Spam" if prediction else "✅ Not Spam (Ham)"

# Example test
if __name__ == "__main__":
    msg = input("Enter an email message: ")
    print("Prediction:", predict_message(msg))
