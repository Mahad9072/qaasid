import re, joblib

model = joblib.load("baseline_v2.joblib")
KW = r"refund|return|wapis|fraud|dhoka|fake|damaged|toota|broken|wrong|galat|nahi aaya|not delivered|replace|allergy"

def clean_text(t):
    t = re.sub(r"http\S+", " ", str(t).lower())
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)
    return re.sub(r"\s+", " ", t).strip()

def analyze(text):
    t = clean_text(text)
    proba = model.predict_proba([t])[0]
    probs = {c: round(float(p), 3) for c, p in zip(model.classes_, proba)}
    top = max(probs.values())
    emotion = max(probs, key=probs.get) if top >= 0.40 else "Uncertain"
    kw = 1.0 if re.search(KW, t) else 0.0
    score = 100 * (0.5*probs.get("Urgent", 0) + 0.3*probs.get("Angry", 0) + 0.2*kw)
    priority = "HIGH" if score >= 50 else "MEDIUM" if score >= 25 else "LOW"
    if emotion == "Uncertain":
        score, priority = 0.0, "LOW"
    return {"emotion": emotion, "probs": probs, "confidence": round(top, 3),
            "urgency_score": round(score, 1), "priority": priority}