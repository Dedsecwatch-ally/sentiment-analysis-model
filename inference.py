# inference.py
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import numpy as np

MODEL_DIR = "sentiment-distilbert"

def load():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    model.to(device)
    return tokenizer, model, device

def predict(texts):
    tokenizer, model, device = load()
    inputs = tokenizer(texts, truncation=True, padding=True, return_tensors="pt", max_length=128).to(device)
    with torch.no_grad():
        outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
    preds = np.argmax(probs, axis=-1)
    label_map = {0: "negative", 1: "positive"}
    return [{"text": t, "prediction": label_map[p], "score": float(probs[i, p])} for i,t,p in zip(range(len(texts)), texts, preds)]

if __name__ == "__main__":
    examples = [
        "This movie was amazing! Brilliant acting and great story.",
        "I hated the movie. Waste of time."
    ]
    print(predict(examples))