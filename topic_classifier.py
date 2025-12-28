# topic_classifier.py — priority-rule wrapper version
import os, sys
sys.path.append(os.getcwd())

# --- Strong high-precision rule checks first ---
def _priority_rule(text: str):
    t = text.lower()
    # Crisis / suicidal
    if any(kw in t for kw in ["suicide", "die", "end my life", "kill myself", "i want to die", "want to end my life", "suicidal"]):
        return "crisis"
    # Depression high-precision cues
    if any(kw in t for kw in ["hopeless", "worthless", "no motivation", "cant get out of bed", "feeling empty", "lost interest", "depressed", "i feel so sad"]):
        return "depression"
    # Relationships / betrayal / breakup
    if any(kw in t for kw in ["betray", "betrayed", "breakup", "break up", "cheated", "fought with", "fight with", "argued with", "friend betrayed", "my friend betrayed"]):
        return "relationships"
    # Academic stressed cues
    if any(kw in t for kw in ["exam", "exams", "study", "studying", "marks", "grades", "results", "parents pressure", "exam stress"]):
        return "academic_stress"
    # Keep anxiety later as ML can catch many variants; do not return anxiety here to avoid false positives
    return None

# --- Existing fallback definitions (try sklearn, then NB, then rule) ---
def _rule_based_classify(text: str):
    t = text.lower()
    if any(word in t for word in ["anxious", "anxiety", "panic", "panic attack", "can't breathe", "nervous", "scared"]):
        return "anxiety"
    if any(word in t for word in ["sad", "hopeless", "depressed", "worthless", "no motivation", "suicidal"]):
        return "depression"
    if any(word in t for word in ["exam", "study", "marks", "grades", "college", "parents pressure", "results"]):
        return "academic_stress"
    if any(word in t for word in ["friend", "relationship", "betray", "breakup", "fight", "argue", "betrayed"]):
        return "relationships"
    if any(word in t for word in ["suicide", "die", "end my life", "kill myself", "want to die"]):
        return "crisis"
    return "general"

# default safe classifier
def _default_rule_then_general(text: str):
    r = _rule_based_classify(text)
    return r

# Attempt to load sklearn TF-IDF + model
_classifier = None
_vect = None
_using = "none"

try:
    from joblib import load
    model_path = os.path.join(os.getcwd(), "classifier_model.pkl")
    vect_path = os.path.join(os.getcwd(), "tfidf_vectorizer.pkl")
    if os.path.exists(model_path) and os.path.exists(vect_path):
        _classifier = load(model_path)
        _vect = load(vect_path)
        _using = "sklearn"
except Exception:
    # try NB fallback if available
    try:
        from topic_classifier_nb import classify_text as _nb_classify
        _classifier = _nb_classify
        _using = "nb_fallback"
    except Exception:
        _using = "rule_only"

# Final classify_text: priority rules → ML/NB → rule fallback
def classify_text(text: str):
    # 1) priority high-precision rules
    pr = _priority_rule(text)
    if pr is not None:
        return pr

    # 2) if we have sklearn model loaded, use it
    if _using == "sklearn" and _classifier is not None and _vect is not None:
        try:
            X = _vect.transform([text])
            return _classifier.predict(X)[0]
        except Exception:
            pass

    # 3) if _classifier is a callable NB fallback
    if callable(_classifier) and _using == "nb_fallback":
        try:
            return _classifier(text)
        except Exception:
            pass

    # 4) final simple rule-based fallback
    return _rule_based_classify(text)

# debug print on import
print(f"topic_classifier: ready — using path: {_using}")
