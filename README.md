# Customer Review Sentiment Analyzer

Classifies product reviews as **Positive / Neutral / Negative**. Trains and compares three models,
reports accuracy / precision / recall / F1 with confusion matrices, and serves the best one through a
REST API and a small web page.

> **Status of the bundled model:** the sandbox this was built in had no internet, so the files in
> `artifacts/` were produced with `python train.py --demo` on *synthetic* data. They prove the pipeline
> and API work, but the metrics are **not** real benchmark results. Follow "Train on real data" below
> (about 2 minutes) to regenerate the model and `evaluation_report.md` with real numbers.

## Project layout
```
preprocess.py        text cleaning (shared by training and serving)
data.py              dataset loading, star->label mapping, class balancing, synthetic demo data
train.py             trains 3 models, selects best, saves model + report + confusion matrices
app.py               Flask API + web UI
templates/index.html web interface
tests/test_all.py    unit + API tests
artifacts/           sentiment_model.joblib, evaluation_report.md, metrics.json, confusion_matrix_*.png
```

## Quick start
```bash
pip install -r requirements.txt
```

### Train on real data (Amazon Fine Food Reviews)
1. Download `Reviews.csv` from Kaggle: <https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews> and put it in `data/`.
2. Train:
```bash
python train.py --data data/Reviews.csv --per-class 30000
```
Other datasets: any CSV with a review-text column and a 1-5 star column works:
`python train.py --data my.csv --text-col review_body --rating-col star_rating`.
(IMDB is binary, so it cannot produce a Neutral class; star-rated Amazon-style data is used instead.)

Outputs are written to `artifacts/` (overwriting the demo ones).

### Run the app
```bash
python app.py                   # http://127.0.0.1:5000
```
```bash
curl -X POST localhost:5000/predict -H "Content-Type: application/json" \
     -d '{"text": "Stopped working after two days. Total waste of money."}'
# {"label":"Negative","confidence":0.99,"probabilities":{"Negative":0.99,"Neutral":0.003,"Positive":0.003},...}

curl -X POST localhost:5000/predict_batch -H "Content-Type: application/json" \
     -d '{"texts": ["Love it", "It is okay"]}'
```
`GET /health` returns the loaded model and its data source. Set `MODEL_PATH` / `PORT` env vars to override defaults.
For production use a WSGI server, e.g. `gunicorn "app:create_app()"`.

### Tests
```bash
python -m unittest discover -s tests
```

## Method
- **Labels:** 1-2 stars = Negative, 3 = Neutral, 4-5 = Positive.
- **Cleaning:** HTML unescape/strip, URL removal, lowercase, `n't` expansion, remove digits/punctuation (keeps `!`),
  squeeze repeated letters, remove stop words **except negations** (`not`, `no`, `never`...), which carry sentiment.
- **Class balance:** Amazon reviews are ~80% positive, so classes are capped at `--per-class` samples. Without this,
  a model scores high accuracy by ignoring Neutral.
- **Features:** TF-IDF, unigrams + bigrams, sublinear tf, `min_df=2`.
- **Models compared:** Logistic Regression, Linear SVM (probability-calibrated), Complement Naive Bayes.
- **Evaluation:** stratified 70/15/15 train/validation/test split. The best model is picked by macro-F1 on
  *validation*; reported metrics come from the untouched *test* set. Macro-averaged precision/recall/F1 are
  reported, plus per-class scores and confusion matrices (counts and row-normalised).

## Limitations
- 3-star reviews are a noisy stand-in for "neutral"; expect Neutral to be the weakest class.
- Bag-of-words cannot detect sarcasm or long-range context. A fine-tuned transformer (e.g. DistilBERT) is the natural next step.
- The model reflects the domain it was trained on (food reviews); expect lower accuracy on e.g. electronics.
