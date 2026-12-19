# Step 2: Find the 26 candidate adjectives and draw sentences to label
# Input:  data/sample.csv
# Output: data/candidates.csv, data/field_words.csv, data/to_label.csv

import random
import pandas as pd
import spacy

# Adjectives from Batalo et al. (2026): novelty and rigour groups
WORDS = ["creative", "emerging", "first", "groundbreaking", "innovative",
         "latest", "novel", "revolutionary", "unique", "unparalleled",
         "unprecedented",
         "accurate", "advanced", "careful", "cohesive", "detailed", "nuanced",
         "powerful", "quality", "reproducible", "rigorous", "robust",
         "scientific", "sophisticated", "strong", "systematic"]
PER_FIELD = 150
SEED = 42


def find_candidates(df, nlp):
    """One row for each time a candidate word is used as an adjective"""
    rows = []
    raw_count = {}
    docs = nlp.pipe(df["text"], batch_size=50)
    for doc, paper_id, field in zip(docs, df["id"], df["field"]):
        for token in doc:
            word = token.text.lower()
            if word not in WORDS:
                continue
            raw_count[field] = raw_count.get(field, 0) + 1
            if token.pos_ != "ADJ":   # e.g. "we first show" is an adverb
                continue
            sent = token.sent
            start = token.idx - sent.start_char
            text = sent.text
            marked = (text[:start] + "[[" + token.text + "]]"
                      + text[start + len(token.text):])
            rows.append({"id": paper_id, "field": field, "word": word,
                         "sentence": marked})
    return pd.DataFrame(rows), raw_count


if __name__ == "__main__":
    df = pd.read_csv("data/sample.csv", dtype={"id": str})
    nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])

    cand, raw_count = find_candidates(df, nlp)
    cand.to_csv("data/candidates.csv", index=False)

    # Word-count baseline: candidate adjectives per 1,000 words
    df["n_words"] = df["text"].str.split().str.len()
    res = df.groupby("field")["n_words"].sum().to_frame()
    res["raw_hits"] = pd.Series(raw_count)
    res["adjective_hits"] = cand["field"].value_counts()
    res["per_1000"] = (res["adjective_hits"] / res["n_words"] * 1000).round(2)
    res.to_csv("data/field_words.csv")
    print(res)

    # Random sentences: same number per field, mixed so every block of
    # three has one from each field. The labeller does not see the field.
    drawn = []
    for field, group in cand.groupby("field"):
        drawn.append(group.sample(PER_FIELD, random_state=SEED).to_dict("records"))
    random.seed(SEED)
    rows = []
    for block in zip(*drawn):
        block = list(block)
        random.shuffle(block)
        rows += block
    out = pd.DataFrame(rows)
    out.insert(0, "nr", range(1, len(out) + 1))
    out.to_csv("data/to_label.csv", index=False)
