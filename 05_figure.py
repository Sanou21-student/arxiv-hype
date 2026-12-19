# Step 5: Figure comparing the methods
# Input:  data/results.csv
# Output: figure1.png

import matplotlib.pyplot as plt
import pandas as pd

ORDER = ["Mathematics", "Economics", "Computer science"]   # bottom to top

res = pd.read_csv("data/results.csv").set_index("field").loc[ORDER]
y = range(len(ORDER))

plt.rcParams["font.family"] = ["Arial", "Liberation Sans", "DejaVu Sans"]
fig, ax = plt.subplots(figsize=(7, 3.4))

ax.scatter(res["1 word count"], y, s=70, color="#8a8984", marker="s",
           label="Word count", zorder=3)
ax.errorbar(res["3 hand labels"], y, xerr=res["3 margin"], fmt="o",
            color="#2a78d6", markersize=9, linewidth=2, capsize=4,
            label="Hand labels, 95% interval", zorder=3)
ax.scatter(res["2 classifier"], [i - 0.22 for i in y], s=70, color="#eb6834",
           marker="D", label="Classifier", zorder=3)

for i, field in enumerate(ORDER):
    row = res.loc[field]
    ax.text(row["1 word count"], i + 0.14, f"{row['1 word count']:.2f}",
            ha="center", fontsize=9, color="#333333")
    ax.text(row["3 hand labels"], i + 0.14, f"{row['3 hand labels']:.2f}",
            ha="center", fontsize=9, color="#333333")
    ax.text(row["2 classifier"], i - 0.46, f"{row['2 classifier']:.2f}",
            ha="center", fontsize=9, color="#333333")

ax.set_yticks(list(y), ORDER, fontsize=10)
ax.set_ylim(-0.6, 2.45)
ax.set_xlim(0, 4.5)
ax.set_xlabel("Hype words per 1,000 words")
ax.grid(axis="x", color="#e6e5e0", linewidth=0.8)
ax.set_axisbelow(True)
for side in ["top", "right", "left"]:
    ax.spines[side].set_visible(False)
ax.tick_params(axis="y", length=0)
ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.16), ncol=3,
          frameon=False, fontsize=9)
fig.savefig("figure1.png", dpi=300, bbox_inches="tight")
