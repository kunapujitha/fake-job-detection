from fastapi import FastAPI
import pickle

app = FastAPI()

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

@app.post("/predict")
def predict(text: str):

    text_vec = vectorizer.transform([text])

    prediction = model.predict(text_vec)[0]
    prob = model.predict_proba(text_vec)[0]

    confidence = max(prob)

    result = "FAKE" if prediction == 1 else "REAL"

    # Explanation
    suspicious_words = ["money", "earn", "fast", "without", "investment", "urgent"]
    found_words = [w for w in suspicious_words if w in text.lower()]

    explanation = "No suspicious keywords found"
    if found_words:
        explanation = f"Suspicious words detected: {', '.join(found_words)}"

    return {
        "prediction": result,
        "confidence": round(confidence * 100, 2),
        "explanation": explanation
    }