# Step 7: Does it help to add our own labels to the training data?
# Run in Google Colab with a GPU: Runtime > Change runtime type > T4 GPU
# Input:  data/labels_final.xlsx, data/to_label.csv, plus Batalo's data
# Output: data/adapted_predictions.csv
#
# "Batalo only"     trains on Batalo's sentences, tests on our 300 sentences
# "Batalo + arXiv"  adds our labels. We split the 300 into five parts, train on
#                   four and test on the fifth, so no sentence is tested by a
#                   model that has seen it.
# Both are repeated with three random starts.

import importlib

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          set_seed)

step3 = importlib.import_module("03_train_classifier")
SEEDS = [1, 2, 3]
FOLDS = 5


def train_and_predict(train_texts, train_labels, test_texts, seed):
    """Start from a fresh DistilBERT, train it, and classify the test texts"""
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(step3.MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        step3.MODEL, num_labels=2).to(step3.device)
    step3.train(model, tokenizer, train_texts, train_labels)
    return step3.predict(model, tokenizer, test_texts)


def show(df, column, seed):
    by_field = {field: round(f1_score(g["label"], g[column], average="macro"), 2)
                for field, g in df.groupby("field")}
    return {"training data": column.rsplit(" ", 1)[0], "seed": seed,
            "accuracy": round(accuracy_score(df["label"], df[column]), 3),
            "macro F1": round(f1_score(df["label"], df[column],
                                       average="macro"), 3), **by_field}


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("No GPU found. Choose Runtime > Change runtime type "
                         "> T4 GPU and run again.")

    batalo = pd.read_csv(step3.BATALO + "train.csv")
    batalo_texts = [step3.mark_word(s, w)
                    for s, w in zip(batalo["sentence"], batalo["jj"])]
    batalo_labels = batalo["binary_decision"].tolist()

    hand = pd.read_excel("data/labels_final.xlsx", sheet_name="Label")
    key = pd.read_csv("data/to_label.csv", dtype={"id": str})
    df = hand[["nr", "label"]].merge(key, on="nr")
    df["label"] = df["label"].astype(int)
    df["text"] = [s.replace("[[", "* ").replace("]]", " *")
                  for s in df["sentence"]]

    results = []
    for seed in SEEDS:
        print("\nSeed", seed, "Batalo only")
        column = f"Batalo only {seed}"
        df[column] = train_and_predict(batalo_texts, batalo_labels,
                                       df["text"].tolist(), seed)
        results.append(show(df, column, seed))

        column = f"Batalo + arXiv {seed}"
        df[column] = 0
        # Equal share of fields and labels in each part, and sentences from
        # the same abstract always in the same part
        folds = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed)
        strata = df["field"] + df["label"].astype(str)
        for fold, (train_i, test_i) in enumerate(
                folds.split(df, strata, groups=df["id"]), start=1):
            print("\nSeed", seed, "Batalo + arXiv, part", fold)
            train_part, test_part = df.iloc[train_i], df.iloc[test_i]
            df.loc[df.index[test_i], column] = train_and_predict(
                batalo_texts + train_part["text"].tolist(),
                batalo_labels + train_part["label"].tolist(),
                test_part["text"].tolist(), seed)
        results.append(show(df, column, seed))

    df.drop(columns="text").to_csv("data/adapted_predictions.csv", index=False)
    res = pd.DataFrame(results)
    print("\nRESULTS")
    print(res.to_string(index=False))
    print("\nAverage of the three random starts")
    print(res.drop(columns="seed").groupby("training data").mean().round(3)
          .to_string())
    for word in ["novel", "rigorous"]:
        part = df[df["word"] == word]
        print("\nShare correct for", word)
        for name in ["Batalo only", "Batalo + arXiv"]:
            right = [(part[f"{name} {s}"] == part["label"]).mean() for s in SEEDS]
            print(name, round(sum(right) / len(right), 2))
