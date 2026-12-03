"""Flask API + web UI.   python app.py  ->  http://127.0.0.1:5000

POST /predict        {"text": "..."}              -> label + class probabilities
POST /predict_batch  {"texts": ["...", "..."]}    -> list of predictions (max 500)
GET  /health         model name + data source
"""
import os
from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request

import preprocess  # noqa: F401  (needed so the pickled pipeline can resolve clean_text)

MODEL_PATH = Path(os.environ.get("MODEL_PATH", Path(__file__).parent / "artifacts" / "sentiment_model.joblib"))
MAX_CHARS, MAX_BATCH = 5000, 500


def create_app(model_path=MODEL_PATH) -> Flask:
    app = Flask(__name__)
    bundle = joblib.load(model_path)
    pipe = bundle["pipeline"]

    def predict(texts):
        probs = pipe.predict_proba(texts)
        classes = list(pipe.classes_)
        out = []
        for text, p in zip(texts, probs):
            i = int(p.argmax())
            out.append({"text": text, "label": classes[i], "confidence": round(float(p[i]), 4),
                        "probabilities": {c: round(float(x), 4) for c, x in zip(classes, p)}})
        return out

    def bad(msg, code=400):
        return jsonify(error=msg), code

    @app.get("/")
    def index():
        return render_template("index.html", model=bundle["model_name"])

    @app.get("/health")
    def health():
        return jsonify(status="ok", model=bundle["model_name"], data_source=bundle.get("data_source"))

    @app.post("/predict")
    def predict_one():
        text = (request.get_json(silent=True) or {}).get("text")
        if not isinstance(text, str) or not text.strip():
            return bad("Provide a non-empty string in 'text'.")
        if len(text) > MAX_CHARS:
            return bad(f"Text too long (max {MAX_CHARS} characters).", 413)
        return jsonify(predict([text])[0])

    @app.post("/predict_batch")
    def predict_many():
        texts = (request.get_json(silent=True) or {}).get("texts")
        if not isinstance(texts, list) or not texts or not all(isinstance(t, str) and t.strip() for t in texts):
            return bad("Provide a non-empty list of non-empty strings in 'texts'.")
        if len(texts) > MAX_BATCH or any(len(t) > MAX_CHARS for t in texts):
            return bad(f"Max {MAX_BATCH} texts of {MAX_CHARS} characters each.", 413)
        return jsonify(predictions=predict(texts))

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
