"""Text cleaning shared by training and serving (must be identical in both)."""
import html
import re

# Standard English stop words MINUS negations/intensifiers, which carry sentiment.
_KEEP = {"not", "no", "nor", "never", "very", "too", "but", "against", "only", "most", "more", "few"}
_STOP = set("""a about above after again all am an and any are as at be because been before being below
between both by can did do does doing down during each from further had has have having he her here hers
herself him himself his how i if in into is it its itself just me my myself of off on once or other our ours
ourselves out over own same she should so some such than that the their theirs them themselves then there
these they this those through to under until up was we were what when where which while who whom why will
with you your yours yourself yourselves""".split()) - _KEEP

_URL = re.compile(r"https?://\S+|www\.\S+")
_TAG = re.compile(r"<[^>]+>")
_NEG_CONTRACTION = re.compile(r"\b(\w+)n't\b")
_NON_ALPHA = re.compile(r"[^a-z\s!]")
_REPEAT = re.compile(r"(.)\1{2,}")
_WS = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase, strip HTML/URLs, expand n't, drop punctuation/digits, squeeze
    letter repeats ('soooo' -> 'soo'), remove neutral stop words. Keeps '!' as a token
    signal and keeps negations ('not', 'never', ...)."""
    if not isinstance(text, str):
        return ""
    t = html.unescape(text).lower()
    t = _TAG.sub(" ", t)
    t = _URL.sub(" ", t)
    t = t.replace("won't", "will not").replace("can't", "can not")
    t = _NEG_CONTRACTION.sub(r"\1 not", t)
    t = _NON_ALPHA.sub(" ", t.replace("!", " ! "))
    t = _REPEAT.sub(r"\1\1", t)
    tokens = [w for w in _WS.split(t) if w and w not in _STOP and (len(w) > 1 or w == "!")]
    return " ".join(tokens)
