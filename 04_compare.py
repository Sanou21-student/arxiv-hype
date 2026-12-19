# Step 4: Compare word counting, the classifier and the hand labels
# Input:  data/labels_final.xlsx, data/to_label.csv, data/predictions.csv,
#         data/field_words.csv
# Output: data/results.csv

from math import sqrt
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score


def scores(true, pred):
    return {"accuracy": (true == pred).mean(),
            "precision": precision_score(true, pred, zero_division=0),
            "recall": recall_score(true, pred, zero_division=0),
            "macro F1": f1_score(true, pred, average="macro", zero_division=0)}


def differences(res, value, margin):
    """Difference between each pair of fields, with a 95% interval"""
    r = res.set_index("field")
    fields = list(r.index)
    for i, a in enumerate(fields):
        for b in fields[i + 1:]:
            d = r.loc[a, value] - r.loc[b, value]
            m = sqrt(r.loc[a, margin] ** 2 + r.loc[b, margin] ** 2)
            print(a, "minus", b, round(d, 2), "interval",
                  round(d - m, 2), "to", round(d + m, 2))


def corrected_share(labelled, unlabelled):
    """Debiased hype share (PPI), Johansen, Koschnick & Vedel (2026):
    average prediction minus the average error in the labelled sentences"""
    error = labelled["classifier"] - labelled["label"]
    share = unlabelled["classifier"].mean() - error.mean()
    se = sqrt(error.var() / len(labelled)
              + unlabelled["classifier"].var() / len(unlabelled))
    return share, 1.96 * se


if __name__ == "__main__":
    hand = pd.read_excel("data/labels_final.xlsx", sheet_name="Label")
    hand = hand[["nr", "label"]].dropna()
    key = pd.read_csv("data/to_label.csv", dtype={"id": str})
    pred = pd.read_csv("data/predictions.csv", dtype={"id": str})
    words = pd.read_csv("data/field_words.csv", index_col="field")

    hand = hand.merge(key[["nr", "id", "sentence"]], on="nr")
    df = pred.merge(hand, on=["id", "sentence"], how="left")
    lab = df[df["label"].notna()].copy()
    lab["label"] = lab["label"].astype(int)
    lab["always hype"] = 1      # this is what the word count assumes
    lab["never hype"] = 0       # the simplest alternative
    print("Labelled sentences:", len(lab))

    print("\nHow well does each method match the hand labels?")
    for name, group in [("All", lab)] + list(lab.groupby("field")):
        for method in ["always hype", "never hype", "classifier"]:
            s = scores(group["label"], group[method])
            print(name, "|", method, "|",
                  {k: round(float(v), 2) for k, v in s.items()})

    rows = []
    for field, group in df.groupby("field"):
        labelled = lab[lab["field"] == field]
        unlabelled = group[group["label"].isna()]
        rate = words.loc[field, "per_1000"]
        share, margin = corrected_share(labelled, unlabelled)
        p = labelled["label"].mean()
        rows.append({"field": field,
                     "1 word count": rate,
                     "2 classifier": rate * group["classifier"].mean(),
                     "3 hand labels": rate * p,
                     "3 margin": rate * 1.96 * sqrt(p * (1 - p) / len(labelled)),
                     "4 corrected": rate * share,
                     "4 margin": rate * margin})
    res = pd.DataFrame(rows)
    print("\nDifferences, hand labels")
    differences(res, "3 hand labels", "3 margin")
    print("\nDifferences, corrected classifier")
    differences(res, "4 corrected", "4 margin")
    res = res.round(2)
    res.to_csv("data/results.csv", index=False)
    print("\nHype words per 1,000 words")
    print(res.to_string(index=False))
