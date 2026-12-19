# Measuring promotional language in arXiv abstracts

Exam project in News and Market Sentiment Analytics (DSK822), SDU, December 2026.

**Question:** Does checking hype words in context change how computer science,
mathematics and economics rank on promotional language in arXiv abstracts?

## How to run

Install the packages, then run the scripts in order from this folder:

    pip install -r requirements.txt
    python -m spacy download en_core_web_sm

| Script | What it does | Output |
|---|---|---|
| `01_get_data.py` | Draws 6,000 abstracts, 500 per field per year | `data/sample.csv` |
| `02_find_words.py` | Finds the 26 adjectives, draws sentences to label | `data/candidates.csv`, `data/field_words.csv`, `data/to_label.csv` |
| `03_train_classifier.py` | Trains DistilBERT and classifies all candidates | `data/predictions.csv` |
| `04_compare.py` | Compares word count, classifier and hand labels | `data/results.csv` |
| `05_figure.py` | Draws Figure 1 | `figure1.png` |
| `06_checks.py` | Labeller agreement and robustness checks | Printed |
| `07_adapt_classifier.py` | Tests whether adding our labels to the training data helps (needs a GPU) | `data/adapted_predictions.csv` |

Script 01 downloads several GB, and script 03 takes about 45 minutes without a
GPU. The outputs of both are included, so you can start from script 04.

## Labels

1 = hype, 0 = not hype. The rules are in the first sheet of the round 2 files.

| File | Content |
|---|---|
| `labels_round1.xlsx`, `labels_round1_second.xlsx` | First round, two labellers |
| `labels_round2.xlsx`, `labels_round2_second.xlsx` | Second round, with written rules |
| `labels_final.xlsx` | Final labels used in the results |

## Sources

- Abstracts: `common-pile/arxiv_abstracts_filtered` on Hugging Face
- Field and year: arXiv metadata on Kaggle (`Cornell-University/arxiv`)
- Training data: Batalo et al. (2026), `hype-busters/eacl2026-hype-dataset`
  on GitHub, under its own licence. Script 03 downloads it directly.

The code was written with help from Claude (Anthropic). See the declaration in the paper.
