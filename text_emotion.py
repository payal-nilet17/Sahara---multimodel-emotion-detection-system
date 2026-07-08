from transformers import pipeline
from typing import Dict

_classifier = None

def _get():
    global _classifier
    if _classifier is None:
        _classifier = pipeline("text-classification",
                               model="j-hartmann/emotion-english-distilroberta-base",
                               return_all_scores=True, top_k=None, truncation=True)
    return _classifier

def analyze_text_emotion(text: str) -> Dict:
    if not text or not text.strip():
        return {"label":"neutral","score":0.0,"all_scores":[]}
    clf = _get()
    res = clf(text)[0]
    best = max(res, key=lambda x: x["score"])
    return {"label": best["label"], "score": float(best["score"]), "all_scores": res}
