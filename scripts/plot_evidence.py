"""Render aggregate PathVQA validation figures without exporting dataset rows."""

import re
import seaborn as sns
from collections import Counter
from pathlib import Path
from figure_data import read_evaluation
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
import numpy as np

root = Path("outputs")
out = root / "figures" / "paper"
out.mkdir(parents=True, exist_ok=True)
ink, teal, red = "#201F1D", "#41403E", "#9D341D"
plt.rcParams.update(
    {"pdf.fonttype": 42, "svg.fonttype": "none", "font.size": 8, "text.color": ink, "font.family": "DejaVu Sans"}
)


def load(path):
    return read_evaluation(path)["predictions"]


base = load(root / "canonical_seed42_val.json")


def align(path):
    rows = load(path)
    for x, y in zip(base, rows, strict=True):
        assert all(x[k] == y[k] for k in ["row_index", "gold_answer_raw", "image_cluster_id"])
    return rows


runs = {p.parent.name[0]: align(p) for p in sorted(root.glob("ablations/*/seed_42_val.json"))}
assert list(runs) == list("ABCDEFGHI")


def correct(rows):
    return np.array([p["correct"] for p in rows], bool)


plt.rcParams.update({"font.family": "DejaVu Serif", "axes.titleweight": "normal", "axes.linewidth": 0.55})


def canvas(title, subtitle, height):
    fig = plt.figure(figsize=(7.2, height))
    fig.text(0.025, 0.93, title, size=12, weight="normal")
    fig.text(0.025, 0.865, subtitle, size=8)
    return fig


def export(fig, name):
    for ext in ["png", "svg", "pdf"]:
        fig.savefig(out / f"{name}.{ext}", dpi=400)
    book.savefig(fig)
    plt.close(fig)


book = PdfPages(out / "evidence.pdf")

models = {"Canon": base, **{k: runs[k] for k in "ABGEFHDCI"}}
hits = np.array([correct(v) for v in models.values()])
tokens = [set(re.findall("[a-z]+", p["question"].lower())) for p in base]
terms = "cells tissue stain nuclei tumor carcinoma metastatic adenocarcinoma necrosis hemorrhage infarction atrophy liver kidney brain spleen".split()
masks = np.array([[word in row for row in tokens] for word in terms])
fig = canvas(
    "Accuracy by pathology term",
    "Validation accuracy (%) among questions containing each term, seed 42",
    5.8,
)
ax = fig.add_axes([0.236, 0.15, 0.59, 0.62])
values = np.array([100 * hits[:, mask].mean(1) for mask in masks])
sns.heatmap(
    values,
    ax=ax,
    cmap=sns.blend_palette(["#FAF9F5", "#D8D5CF", "#746F68", "#161514"], as_cmap=True),
    vmin=0,
    vmax=100,
    annot=True,
    fmt=".0f",
    linewidths=0.6,
    linecolor="white",
    cbar=False,
    xticklabels=list(models),
    yticklabels=terms,
)
for text in ax.texts:
    text.set_color("white" if float(text.get_text()) >= 60 else "#141312")
ax.xaxis.tick_top()
ax.tick_params(length=0, labelrotation=0)
for i in [1, 5, 9]:
    ax.axvline(i, color=ink, lw=1.1)
for i in [4, 8, 12]:
    ax.axhline(i, color=ink, lw=0.8)
bars = fig.add_axes([0.84, 0.15, 0.15, 0.62])
bars.set(xlim=(0, 320), ylim=(16, 0))
bars.axis("off")
bars.set_title("Questions", fontsize=8, loc="left")
for i, n in enumerate(masks.sum(1)):
    bars.barh(i + 0.5, n, height=0.48, color=teal)
    bars.text(n + 8, i + 0.5, str(n), va="center")
fig.text(
    0.03,
    0.077,
    "Canon = canonical. A, B, G, E use regex parsing. F, H, D, C use learned parsing. I is neural only.",
    size=7.5,
)
fig.text(
    0.03,
    0.035,
    "Exact word matches can overlap. Terms describe question text. The canonical model used a separate training protocol.",
    size=7,
)
export(fig, "answer_map")

fig = canvas(
    "Answer changes after image shuffling",
    "Canonical checkpoint, validation split. Each pair compares the same questions under both conditions.",
    4.1,
)
other = align(root / "canonical_seed42_image_dependence/val_shuffled.json")
a, b = correct(base), correct(other)
ax = fig.add_axes([0.18, 0.23, 0.57, 0.50])
ax.set(
    xlim=(0, 100),
    ylim=(4.6, -0.6),
    yticks=range(5),
    yticklabels=["All questions", "Identity", "Location", "Yes/no", "Count"],
    xlabel="Accuracy within each group (%)",
)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(axis="y", length=0, pad=7)
ax.grid(axis="x", color="#DDDAD5", lw=0.45)
ax.set_axisbelow(True)
for j, heading in enumerate(["Lost", "Gained", "Net"]):
    ax.text(105 + j * 13, -0.75, heading, ha="center", weight="bold")
for i, t in enumerate([None, "identity", "location", "yes_no", "count"]):
    mask = np.array([t is None or p["qtype"] == t for p in base])
    lost = int((mask & a & ~b).sum())
    gained = int((mask & ~a & b).sum())
    x, y = 100 * a[mask].mean(), 100 * b[mask].mean()
    ax.plot([x, y], [i, i], color="#89847D", lw=1.5)
    ax.plot(x, i, "o", mfc="white", mec=ink, ms=5)
    ax.plot(y, i, "s", color=red, ms=4)
    for j, n in enumerate([lost, gained, gained - lost]):
        ax.text(
            105 + j * 13, i, f"{n:+,}" if j == 2 else f"{n:,}", ha="center", va="center", color=red if j == 2 else ink
        )
ax.plot([], [], "o", mfc="white", mec=ink, label="Original image")
ax.plot([], [], "s", color=red, label="Shuffled image")
ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.01))
fig.text(
    0.025,
    0.05,
    "Counts refer to correct answers. Overall accuracy fell from 60.28% to 42.88%. The count group contains 21 questions.",
    size=7,
)
export(fig, "image_flow")
fig = canvas(
    "Reference and predicted answers",
    "Canonical validation, 12 most frequent reference answers. Each row gives prediction percentages.",
    5.7,
)

answers = [w for w, n in Counter(p["gold_answer_raw"] for p in base).most_common(12)]
matrix = np.zeros((12, 13))
for p in base:
    if p["gold_answer_raw"] in answers:
        pred = p["predicted_answer"]
        matrix[answers.index(p["gold_answer_raw"]), answers.index(pred) if pred in answers else -1] += 1
ax = fig.add_axes([0.21, 0.09, 0.75, 0.59])
rates = 100 * matrix / matrix.sum(1, keepdims=True)
sns.heatmap(
    rates,
    ax=ax,
    cmap="Greys",
    vmin=0,
    vmax=100,
    annot=np.where(rates > 0, np.char.mod("%.1f", rates), ""),
    fmt="",
    annot_kws={"size": 7},
    linewidths=0.6,
    cbar=False,
    xticklabels=answers + ["All others"],
    yticklabels=[f"{w}  ({int(n)})" for w, n in zip(answers, matrix.sum(1), strict=True)],
)
for text in ax.texts:
    text.set_color("white" if float(text.get_text() or 0) >= 60 else "#141312")
ax.xaxis.tick_top()
ax.tick_params(length=0)
plt.setp(ax.get_xticklabels(), rotation=35, ha="left", rotation_mode="anchor")
plt.setp(ax.get_yticklabels(), rotation=0)
for i in range(12):
    ax.add_patch(Rectangle((i, i), 1, 1, fill=False, ec=red, lw=1.1))
fig.text(
    0.03,
    0.03,
    "Rows show reference answers and support. Columns show predictions. Outlined cells mark exact agreement. Empty cells are zero.",
    size=7,
)
export(fig, "confusion")
book.close()
