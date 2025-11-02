# app.py
import streamlit as st
import pickle

# Load model and vectorizer
model = pickle.load(open("models/spam_model.pkl", "rb"))
vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))

st.title("📧 Email Spam Detection App")

st.write("Enter an email message below to check if it's spam or not.")

user_input = st.text_area("✉️ Email Message", height=150)

if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("Please enter a message.")
    else:
        input_vector = vectorizer.transform([user_input])
        result = model.predict(input_vector)[0]
        if result:
            st.error("🚫 This is a Spam message!")
        else:
            st.success("✅ This is NOT Spam.")
