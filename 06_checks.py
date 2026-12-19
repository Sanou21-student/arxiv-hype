# Step 6: Agreement between labellers and robustness checks
# Input:  label files, data/sample.csv, data/predictions.csv, data/to_label.csv,
#         data/field_words.csv

import os

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


def read_labels(name):
    df = pd.read_excel("data/" + name, sheet_name="Label")
    return df[["nr", "label"]].dropna()


def kappa(a, b):
    """Cohen's kappa: agreement beyond what luck would give"""
    agree = (a == b).mean()
    luck = sum((a == k).mean() * (b == k).mean() for k in [0, 1])
    return agree, (agree - luck) / (1 - luck)


if __name__ == "__main__":
    print("Agreement between the two labellers")
    for name in ["round1", "round2"]:
        both = read_labels(f"labels_{name}.xlsx").merge(
            read_labels(f"labels_{name}_second.xlsx"), on="nr")
        agree, k = kappa(both["label_x"], both["label_y"])
        print(name, len(both), "agree", round(agree, 2), "kappa", round(k, 2))
        if name == "round2":
            boot = []
            for i in range(2000):
                b = both.sample(len(both), replace=True, random_state=i)
                boot.append(kappa(b["label_x"], b["label_y"])[1])
            print("95% interval:", pd.Series(boot).quantile([0.025, 0.975])
                  .round(2).tolist())

    r2 = read_labels("labels_round2.xlsx")
    final = read_labels("labels_final.xlsx")
    both = r2.merge(final, on="nr")
    print("Labels changed after round 2:",
          (both["label_x"] != both["label_y"]).sum())

    sample = pd.read_csv("data/sample.csv", dtype={"id": str})
    sample["n_words"] = sample["text"].str.split().str.len()
    pred = pd.read_csv("data/predictions.csv", dtype={"id": str})
    pred = pred.merge(sample[["id", "year"]], on="id")
    words = sample.groupby(["field", "year"])["n_words"].sum()
    groups = pred.groupby(["field", "year"])["classifier"]
    print("\nWord count per 1,000 words, by year")
    print((groups.size() / words * 1000).round(2).unstack())
    print("\nClassifier per 1,000 words, by year")
    print((groups.sum() / words * 1000).round(2).unstack())

    print("\nWhat if every 'rigorous' counted as hype?")
    key = pd.read_csv("data/to_label.csv")
    lab = final.merge(key, on="nr")
    lab.loc[lab["word"] == "rigorous", "label"] = 1
    rate = pd.read_csv("data/field_words.csv", index_col="field")["per_1000"]
    print((rate * lab.groupby("field")["label"].mean()).round(2))

    print("\nShare of abstracts with 'state-of-the-art'")
    has = sample["text"].str.contains("state-of-the-art|state of the art",
                                      case=False)
    print(has.groupby(sample["field"]).mean().round(3))

    print("\nSimple rule: only 'novel' is hype, everything else is not")
    lab = final.merge(key, on="nr")
    rule = (lab["word"] == "novel").astype(int)
    print("accuracy", round(accuracy_score(lab["label"], rule), 2),
          "macro F1", round(f1_score(lab["label"], rule, average="macro"), 2))

    if os.path.exists("data/adapted_predictions.csv"):   # made by script 07
        adapted = pd.read_csv("data/adapted_predictions.csv")
        rest = adapted[adapted["word"] != "novel"]
        groups = [("All", adapted), ("Without novel", rest)]
        groups += list(adapted.groupby("field"))
        print("\nRetraining, average of three random starts")
        for group_name, g in groups:
            print(group_name, "| never hype | accuracy",
                  round((g["label"] == 0).mean(), 3))
            for name in ["Batalo only", "Batalo + arXiv"]:
                runs = [g[f"{name} {s}"] for s in [1, 2, 3]]
                acc = sum(accuracy_score(g["label"], r) for r in runs) / 3
                f1 = sum(f1_score(g["label"], r, average="macro")
                         for r in runs) / 3
                print(group_name, "|", name, "| accuracy", round(acc, 3),
                      "macro F1", round(f1, 3))
