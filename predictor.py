"""Preprocessing + loading of any of our four saved models. Used by the notebook and by the Streamlit demo."""
import os, re, json, unicodedata
from pathlib import Path
import numpy as np
os.environ.setdefault("KERAS_BACKEND", "torch")

URL_RE = re.compile(r"https?://\S+")

def clean_light(text):                       # Transformers
    return URL_RE.sub(" <url> ", str(text)).strip()

def clean_strong(text):                      # classical and RNN
    t = unicodedata.normalize("NFKC", str(text)).lower()
    t = URL_RE.sub(" <url> ", t)
    t = re.sub(r"(.)\1{3,}", r"\1\1\1", t)   # wwwwwww -> www
    return re.sub(r"\s+", " ", t).strip()

_tagger = None
def tokenize(text):
    global _tagger
    if _tagger is None:
        import fugashi
        _tagger = fugashi.Tagger()
    return [w.surface for w in _tagger(clean_strong(text))]

def encode(texts, word_to_id, max_len):
    X = np.zeros((len(texts), max_len), dtype="int32")          # 0 = padding, 1 = unknown word
    for row, text in enumerate(texts):
        ids = [word_to_id.get(t, 1) for t in tokenize(text)][:max_len] or [1]
        X[row, :len(ids)] = ids
    return X

def transformer_proba(model, tokenizer, texts, max_len, device, batch_size=64):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tokenizer([clean_light(t) for t in texts[i:i + batch_size]], truncation=True,
                            max_length=max_len, padding=True, return_tensors="pt").to(device)
            out.append(torch.softmax(model(**enc).logits.float(), dim=-1).cpu().numpy())
    return np.concatenate(out)

class Predictor:
    def __init__(self, model_dir):
        d = Path(model_dir)
        info = json.loads((d / "training_summary.json").read_text(encoding="utf-8"))
        label_map = json.loads((d / "label_map.json").read_text(encoding="utf-8"))
        self.classes = [label_map[str(i)] for i in range(len(label_map))]
        self.family = info["family"]
        if self.family == "classical":
            import joblib
            self.model = joblib.load(d / "model.joblib")
        elif self.family == "rnn":
            import keras
            self.model = keras.saving.load_model(d / "model.keras")
            tok = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
            self.word_to_id, self.max_len = tok["word_to_id"], tok["max_len"]
        else:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.tokenizer = AutoTokenizer.from_pretrained(d)
            self.model = AutoModelForSequenceClassification.from_pretrained(d).float().to(self.device)
            self.max_len = info["max_len"]

    def predict_proba(self, texts):
        texts = [str(t) for t in texts]
        if not texts:
            return np.zeros((0, len(self.classes)))
        if self.family == "classical":
            return self.model.predict_proba([clean_strong(t) for t in texts])
        if self.family == "rnn":
            return self.model.predict(encode(texts, self.word_to_id, self.max_len), batch_size=256, verbose=0)
        return transformer_proba(self.model, self.tokenizer, texts, self.max_len, self.device)
