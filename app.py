"""
Fake News Detection — Flask Web Application
AICTE Internship Project
"""

from flask import Flask, render_template, request, jsonify
import pickle
import re
import os

app = Flask(__name__)

# ─── Load Model ───────────────────────────────────────────────────────────────
MODEL_PATH = "models/best_model.pkl"
VEC_PATH   = "models/vectorizer.pkl"
NAME_PATH  = "models/model_name.txt"

model, vectorizer, model_name = None, None, "Unknown"

def load_artifacts():
    global model, vectorizer, model_name
    if os.path.exists(MODEL_PATH) and os.path.exists(VEC_PATH):
        with open(MODEL_PATH, "rb") as f: model = pickle.load(f)
        with open(VEC_PATH,   "rb") as f: vectorizer = pickle.load(f)
        if os.path.exists(NAME_PATH):
            with open(NAME_PATH) as f: model_name = f.read().strip()
        return True
    return False

load_artifacts()

# ─── Text Preprocessing ───────────────────────────────────────────────────────
def preprocess(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def get_linguistic_signals(text):
    signals = []
    t = text.upper()
    caps = sum(1 for c in text if c.isupper())
    if text.count('!') >= 2:
        signals.append(("Excessive exclamation marks", "warning"))
    if caps / max(len(text), 1) > 0.3:
        signals.append(("High ratio of CAPITAL letters", "warning"))
    clickbait = ["won't believe","shocking","exposed","secret","they don't want",
                 "you need to know","breaking","urgent","share before","deleted"]
    for kw in clickbait:
        if kw in text.lower():
            signals.append((f'Clickbait phrase detected: "{kw}"', "warning"))
            break
    if len(text.split()) < 10:
        signals.append(("Very short text — low confidence", "info"))
    return signals

# ─── Routes ───────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    ready = model is not None
    return render_template("index.html", model_name=model_name, model_ready=ready)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "Please enter some text."}), 400
    if len(text.split()) < 5:
        return jsonify({"error": "Please enter at least 5 words."}), 400
    if model is None:
        return jsonify({"error": "Model not loaded. Please run train.py first."}), 500

    clean = preprocess(text)
    vec   = vectorizer.transform([clean])
    pred  = int(model.predict(vec)[0])
    # Dataset: label 1=Real, label 0=Fake
    # model.predict_proba[:,0] = P(Fake), model.predict_proba[:,1] = P(Real)
    try:
        proba = model.predict_proba(vec)[0]
        real_prob = float(proba[1]) * 100   # class 1 = Real
        fake_prob = float(proba[0]) * 100   # class 0 = Fake
        conf = real_prob if pred == 1 else fake_prob
    except Exception:
        conf = 100.0
        real_prob = 100.0 if pred == 1 else 0.0
        fake_prob = 100.0 - real_prob

    signals = get_linguistic_signals(text)

    return jsonify({
        "prediction": pred,
        "label": "REAL" if pred == 1 else "FAKE",
        "confidence": round(conf, 2),
        "fake_prob": round(fake_prob, 2),
        "real_prob": round(real_prob, 2),
        "signals": signals,
        "word_count": len(text.split()),
    })

@app.route("/results")
def results():
    charts = {
        "confusion": os.path.exists("static/confusion_matrix.png"),
        "comparison": os.path.exists("static/model_comparison.png"),
        "roc": os.path.exists("static/roc_curves.png"),
        "distribution": os.path.exists("static/label_distribution.png"),
    }
    return render_template("results.html", model_name=model_name, charts=charts)

if __name__ == "__main__":
    print("Starting Fake News Detection App...")
    print("Visit: http://127.0.0.1:5000")
    app.run(debug=True)
