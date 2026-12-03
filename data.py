"""Dataset loading. Labels: rating 1-2 -> Negative, 3 -> Neutral, 4-5 -> Positive."""
import random
import pandas as pd

LABELS = ["Negative", "Neutral", "Positive"]


def rating_to_label(r: float) -> str:
    return "Negative" if r <= 2 else "Neutral" if r == 3 else "Positive"


def load_csv(path: str, text_col: str = "Text", rating_col: str = "Score") -> pd.DataFrame:
    """Works out-of-the-box with Kaggle 'Amazon Fine Food Reviews' (Reviews.csv: Text, Score).
    Any CSV with a review-text column and a 1-5 star column works via --text-col/--rating-col."""
    df = pd.read_csv(path, usecols=[text_col, rating_col]).dropna()
    df = df.rename(columns={text_col: "text", rating_col: "rating"})
    df["label"] = df["rating"].astype(float).map(rating_to_label)
    return df[["text", "label"]].drop_duplicates(subset="text")


def balance(df: pd.DataFrame, per_class: int | None, seed: int = 42) -> pd.DataFrame:
    """Amazon data is ~80% positive. Cap each class so the Neutral class is learnable
    and accuracy is not just 'always say Positive'."""
    if not per_class:
        return df
    parts = [g.sample(min(len(g), per_class), random_state=seed) for _, g in df.groupby("label")]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


# ---------------- synthetic demo data (pipeline smoke-test only) ----------------
_POS = ["love this", "works great", "excellent quality", "highly recommend", "very happy with it",
        "fantastic value", "exactly what I needed", "arrived early and perfect", "five stars",
        "better than expected", "so easy to use", "the battery life is amazing"]
_NEG = ["terrible product", "broke after two days", "complete waste of money", "do not buy",
        "very disappointed", "stopped working", "poor quality", "does not work as described",
        "returned it immediately", "awful customer service", "cheap and flimsy", "never again"]
_NEU = ["it is okay", "average product", "does the job", "nothing special", "decent for the price",
        "works but not great", "about what I expected", "mixed feelings", "fine I guess",
        "some good some bad", "neither good nor bad", "acceptable"]
_FILL = ["I bought this last month.", "Shipping took a week.", "The packaging was plain.",
         "I use it daily.", "Got it as a gift.", "Color is as pictured.", "My family tried it too."]


def make_demo_data(n: int = 6000, seed: int = 42) -> pd.DataFrame:
    """Noisy synthetic reviews: 15% of reviews borrow a phrase from another class, so the
    task is not trivially separable. NOT a real benchmark - for testing the code only."""
    rng = random.Random(seed)
    pools = {"Positive": _POS, "Negative": _NEG, "Neutral": _NEU}
    rows = []
    for i in range(n):
        label = LABELS[i % 3]
        parts = [rng.choice(pools[label]), rng.choice(_FILL)]
        if rng.random() < 0.15:
            parts.append(rng.choice(pools[rng.choice([l for l in LABELS if l != label])]))
        rng.shuffle(parts)
        rows.append((" ".join(p.capitalize() + "." for p in parts), label))
    return pd.DataFrame(rows, columns=["text", "label"])
