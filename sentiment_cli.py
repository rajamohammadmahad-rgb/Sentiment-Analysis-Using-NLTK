import os
import joblib
import nltk 
from nltk.sentiment import SentimentIntensityAnalyzer

os.chdir(os.path.dirname(os.path.abspath(__file__)))

model = joblib.load("sentiment_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")
le = joblib.load("label_encoder.pkl")
sia = SentimentIntensityAnalyzer()
def input_output():
    user_input = input("please provide your Sentiment: ").strip()

    if not user_input:
        print("Please enter some text.")
        return input_output()
    
    return user_input
def transform():
    user_input = input_output()
    X_test_tfidf = tfidf.transform([user_input])
    prediction = model.predict(X_test_tfidf)[0]
    predicted_sentiment = le.inverse_transform([prediction])[0]
    probabilities = model.predict_proba(X_test_tfidf)[0]
    confidence = max(probabilities) * 100

    sia_prediction = sia.polarity_scores(user_input)
    compound = sia_prediction['compound']
    if compound >= 0.05:
        vader_prediction = 'Positive'
    elif compound <= -0.05:
        vader_prediction = 'Negative'
    else:
        vader_prediction = "Neutral"
    print(f"Model prediction: {predicted_sentiment}")
    print(f"Model confidence: {confidence:.2f}%")
    print(f"VADER prediction: {vader_prediction}")
    print(f"VADER compound score: {compound:.4f}")

    if vader_prediction != predicted_sentiment:
        print(f"The overall prediction is {predicted_sentiment} (Logistic Regression).")
    else:
        print(f"Both models agree: {predicted_sentiment}")

def loop_for_more_values():
    another = True
    while another:
        entry = input("Would you like to add another sentiment(y/n):")
        if entry.lower() == "y":
            transform()
        elif entry.lower() == "n":
            another = False
        else:
            print("please insert either y or n: ")
transform()
loop_for_more_values()

