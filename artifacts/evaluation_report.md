# Evaluation Report - Customer Review Sentiment Analyzer

> **WARNING: these numbers come from synthetic demo data and only prove the pipeline runs. Re-run `train.py --data <real CSV>` to regenerate this report with real results.**

## Setup
- Data: SYNTHETIC DEMO DATA (not a real benchmark) (6,000 reviews after de-duplication / class balancing)
- Labels: 1-2 stars = Negative, 3 = Neutral, 4-5 = Positive
- Split (stratified): train 4,200 / validation 900 / test 900
- Features: TF-IDF on unigrams + bigrams (sublinear tf, min_df=2) after cleaning (HTML/URL removal, lowercasing, n't expansion, stop-word removal that *keeps negations*)
- Model selection: highest **macro-F1 on the validation set**; all numbers below are on the untouched **test set**.

## Model comparison (test set, macro-averaged)

| Model | Accuracy | Precision | Recall | F1 | Val F1 | Train time |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.912 | 0.912 | 0.912 | 0.912 | 0.931 | 0.3s |
| Linear SVM (calibrated) | 0.911 | 0.911 | 0.911 | 0.911 | 0.931 | 0.3s |
| Complement Naive Bayes **(best)** | 0.924 | 0.925 | 0.924 | 0.924 | 0.932 | 0.2s |

## Per-class results

### Logistic Regression
```
              precision    recall  f1-score   support

    Negative      0.913     0.913     0.913       300
     Neutral      0.918     0.890     0.904       300
    Positive      0.906     0.933     0.920       300

    accuracy                          0.912       900
   macro avg      0.912     0.912     0.912       900
weighted avg      0.912     0.912     0.912       900
```
### Linear SVM (calibrated)
```
              precision    recall  f1-score   support

    Negative      0.910     0.913     0.912       300
     Neutral      0.924     0.887     0.905       300
    Positive      0.900     0.933     0.917       300

    accuracy                          0.911       900
   macro avg      0.911     0.911     0.911       900
weighted avg      0.911     0.911     0.911       900
```
### Complement Naive Bayes
```
              precision    recall  f1-score   support

    Negative      0.915     0.937     0.926       300
     Neutral      0.931     0.903     0.917       300
    Positive      0.927     0.933     0.930       300

    accuracy                          0.924       900
   macro avg      0.925     0.924     0.924       900
weighted avg      0.925     0.924     0.924       900
```

## Confusion matrices
Best model: ![best](confusion_matrix_best.png)

| Actual \ Predicted | Negative | Neutral | Positive |
|---|---|---|---|
| Negative | 281 | 10 | 9 |
| Neutral | 16 | 271 | 13 |
| Positive | 10 | 10 | 280 |

## Analysis & limitations
- Neutral (3-star) reviews are normally the hardest class: they share vocabulary with both extremes, so most errors in the confusion matrix involve Neutral. Check the per-class recall above.
- 3-star reviews are a noisy proxy for 'neutral' sentiment (many are mixed or sarcastic).
- Bag-of-words models cannot capture sarcasm or long-range context; a fine-tuned transformer would likely add a few F1 points at much higher cost.
- Class balancing was applied; on the natural (~80% positive) distribution, accuracy would look higher but macro-F1 would not.