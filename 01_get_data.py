# Step 1: Build a sample of arXiv abstracts from three fields
# Output: data/sample.csv

import json
import os
import random
import pandas as pd

FIELDS = {"cs": "Computer science", "math": "Mathematics", "econ": "Economics"}
YEARS = [2019, 2020, 2021, 2022]
PER_YEAR = 500      # abstracts per field per year
MIN_WORDS = 50      # shorter texts are often not real abstracts
SEED = 42


def get_year(arxiv_id):
    """Submission year from the id, e.g. 1803.01234 is March 2018"""
    if "/" in arxiv_id:             # old ids, before April 2007
        return None
    if arxiv_id.startswith("2212"):  # December 2022 is after ChatGPT
        return None
    return 2000 + int(arxiv_id[:2])


def get_fields(metadata_lines):
    """Dictionary: arXiv id -> field, using the primary (first) category"""
    id_to_field = {}
    for line in metadata_lines:
        paper = json.loads(line)
        primary = paper["categories"].split()[0]
        main = primary.split(".")[0]
        if main in FIELDS and get_year(paper["id"]) in YEARS:
            id_to_field[paper["id"]] = FIELDS[main]
    return id_to_field


def get_abstracts(dataset, id_to_field):
    """Keep abstracts from our fields and count what we drop"""
    rows = []
    dropped = {"too short": 0, "withdrawn": 0}
    for doc in dataset:
        if doc["id"] not in id_to_field:
            continue
        text = " ".join(doc["text"].split())
        if "been withdrawn by" in text.lower():
            dropped["withdrawn"] += 1
        elif len(text.split()) < MIN_WORDS:
            dropped["too short"] += 1
        else:
            rows.append({"id": doc["id"], "field": id_to_field[doc["id"]],
                         "year": get_year(doc["id"]), "text": text})
    return rows, dropped


def draw_sample(rows):
    """Same number of random abstracts per field and year"""
    random.seed(SEED)
    sample = []
    for field in FIELDS.values():
        for year in YEARS:
            group = [r for r in rows if r["field"] == field and r["year"] == year]
            n = min(PER_YEAR, len(group))
            print(field, year, "available:", len(group), "sampled:", n)
            sample += random.sample(group, n)
    return sample


if __name__ == "__main__":
    import kagglehub
    from datasets import load_dataset

    folder = kagglehub.dataset_download("Cornell-University/arxiv")
    path = os.path.join(folder, "arxiv-metadata-oai-snapshot.json")
    with open(path, encoding="utf-8") as f:
        id_to_field = get_fields(f)
    print("Papers in our fields and years:", len(id_to_field))

    dataset = load_dataset("common-pile/arxiv_abstracts_filtered", split="train")
    rows, dropped = get_abstracts(dataset, id_to_field)
    print("Kept:", len(rows), "Dropped:", dropped)

    os.makedirs("data", exist_ok=True)
    pd.DataFrame(draw_sample(rows)).to_csv("data/sample.csv", index=False)
