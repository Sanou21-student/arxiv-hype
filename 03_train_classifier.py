# Step 3: Train DistilBERT on Batalo et al. (2026) and classify our sentences
# Run in Google Colab with a GPU: Runtime > Change runtime type > T4 GPU
# Input:  data/candidates.csv, plus Batalo's data from GitHub
# Output: data/predictions.csv

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          set_seed)

MODEL = "distilbert-base-uncased"
BATALO = ("https://raw.githubusercontent.com/hype-busters/"
          "eacl2026-hype-dataset/main/data/")
EPOCHS = 4
BATCH = 16
LEARNING_RATE = 2e-5
SEED = 42
device = "cuda" if torch.cuda.is_available() else "cpu"


def mark_word(sentence, word):
    """Put stars around the word, so the model knows which one we ask about"""
    start = sentence.lower().find(word.lower())
    if start == -1:
        return sentence
    end = start + len(word)
    return sentence[:start] + "* " + sentence[start:end] + " *" + sentence[end:]


def encode(texts, tokenizer):
    return tokenizer(list(texts), padding=True, truncation=True,
                     max_length=128, return_tensors="pt").to(device)


def train(model, tokenizer, texts, labels):
    data = list(zip(texts, labels))
    loader = DataLoader(data, batch_size=BATCH, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    model.train()
    for epoch in range(EPOCHS):
        total = 0
        for batch_texts, batch_labels in loader:
            out = model(**encode(batch_texts, tokenizer),
                        labels=batch_labels.to(device))
            out.loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total += out.loss.item()
        print("Epoch", epoch + 1, "loss", round(total / len(loader), 3))


def predict(model, tokenizer, texts):
    """1 = hype, 0 = not hype"""
    model.eval()
    result = []
    for i in range(0, len(texts), 64):
        with torch.no_grad():
            logits = model(**encode(texts[i:i + 64], tokenizer)).logits
        result += logits.argmax(dim=1).tolist()
    return result


if __name__ == "__main__":
    set_seed(SEED)
    train_df = pd.read_csv(BATALO + "train.csv")
    test_df = pd.read_csv(BATALO + "test.csv")
    for df in [train_df, test_df]:
        df["text"] = [mark_word(s, w) for s, w in zip(df["sentence"], df["jj"])]
    print("Train:", len(train_df), "Test:", len(test_df), "Device:", device)

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=2).to(device)
    train(model, tokenizer, train_df["text"].tolist(),
          train_df["binary_decision"].tolist())

    # How good is it on the kind of text it was trained on?
    pred = predict(model, tokenizer, test_df["text"].tolist())
    true = test_df["binary_decision"]
    print("Batalo test set: accuracy", round(accuracy_score(true, pred), 3),
          "macro F1", round(f1_score(true, pred, average="macro"), 3))

    # Classify all candidate words in our arXiv sample
    cand = pd.read_csv("data/candidates.csv", dtype={"id": str})
    texts = [s.replace("[[", "* ").replace("]]", " *") for s in cand["sentence"]]
    cand["classifier"] = predict(model, tokenizer, texts)
    cand.to_csv("data/predictions.csv", index=False)
    print(cand.groupby("field")["classifier"].mean().round(3))
