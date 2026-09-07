"""Descriptive single-seed PathVQA figures from saved predictions."""

from pathlib import Path
from figure_data import read_evaluation as read
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

root = Path("outputs")
out = root / "figures" / "manuscript"
out.mkdir(exist_ok=True, parents=True)
ink, blue, orange, green = "#191816", "#303030", "#A13921", "#747474"
plt.rcParams.update(
    {
        "font.size": 8,
        "font.family": "DejaVu Serif",
        "axes.linewidth": 0.55,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#807C76",
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.titlelocation": "left",
        "axes.titleweight": "normal",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "axes.axisbelow": True,
    }
)


runs = {p.parent.name[0]: read(p) for p in sorted(root.glob("ablations/*/seed_42_val.json"))}
assert list(runs) == list("ABCDEFGHI")
canonical = read(root / "canonical_seed42_val.json")
controls = {
    s: read(root / f"canonical_seed42_image_dependence/val_{s}.json")
    for s in ["actual", "blank", "shuffled", "image_only"]
}


def ids(d):
    return [(p["row_index"], p["image_cluster_id"], p["gold_answer_raw"]) for p in d["predictions"]]


reference = ids(canonical)
assert all(ids(d) == reference for d in [*runs.values(), *controls.values()])
assert all(d["checkpoint_sha256"] == canonical["checkpoint_sha256"] for d in controls.values())


def scores(d):
    return np.array([p["correct"] for p in d["predictions"]], float) * 100


assert np.array_equal(scores(canonical), scores(controls["actual"]))
_, groups = np.unique([r[1] for r in reference], return_inverse=True)
sizes = np.bincount(groups)
rng = np.random.default_rng(42)
weights = rng.multinomial(len(sizes), np.ones(len(sizes)) / len(sizes), size=5000).astype(float)


def estimate(values, mask=None):
    if mask is None:
        mask = np.ones(len(groups), bool)
    counts = weights @ np.bincount(groups[mask], minlength=len(sizes))
    sums = weights @ np.bincount(groups[mask], weights=values[mask], minlength=len(sizes))
    return values[mask].mean(), *np.percentile(sums[counts > 0] / counts[counts > 0], [2.5, 97.5])


def point(ax, i, result, color):
    x, low, h = result
    ax.plot([low, h], [i, i], color=color, lw=1.6)
    ax.plot(x, i, "o", ms=5, color=color, mec="white", mew=0.6)


def rows(ax, labels, title, xlabel):
    ax.set(yticks=range(len(labels)), yticklabels=labels, ylim=(len(labels) - 0.5, -0.5), title=title, xlabel=xlabel)
    ax.grid(axis="x", color="#E4E1DD", lw=0.6)
    ax.tick_params(axis="y", length=0)


pdf = PdfPages(out / "manuscript.pdf")


def save(fig, name, caption):
    fig.supxlabel(caption, fontsize=7, color="#373430")
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(out / f"{name}.{ext}", dpi=400)
    pdf.savefig(fig)
    plt.close(fig)


fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.4), layout="constrained", width_ratios=[1.15, 1])
order = "ABGEFHDCI"
labels = [
    "A   Regex / hard / static",
    "B   Regex / hard / learned",
    "G   Regex / diff. / static",
    "E   Regex / diff. / learned",
    "F   Learned / hard / static",
    "H   Learned / hard / learned",
    "D   Learned / diff. / static",
    "C   Learned / diff. / learned",
    "I    Neural only",
]
rows(a, labels, "a   Validation accuracy", "Accuracy (%)")
rows(b, list(order), "b   Paired difference from I", "Accuracy difference (pp)")
b.axvline(0, color=ink, ls=":", lw=1)
for i, k in enumerate(order):
    c = blue if i < 4 else orange if i < 8 else ink
    y = scores(runs[k])
    point(a, i, estimate(y), c)
    point(b, i, estimate(y - scores(runs["I"])), c)
    a.text(50, i, f"{y.mean():.2f}", va="center", ha="right", fontsize=7)
    b.text(15, i, f"{y.mean() - runs['I']['accuracy']:+.2f}", va="center", ha="right", fontsize=7)
for ax in [a, b]:
    ax.set_xlim((32, 50.5) if ax is a else (-3, 15.5))
    for v in [3.5, 7.5]:
        ax.axhline(v, color="#C7C3BC", lw=0.7)
save(
    fig,
    "01_ablation",
    "Parser / executor / gate.  Seed 42.  6,259 questions across 832 image clusters.  95% cluster bootstrap intervals",
)
types = ["identity", "location", "yes_no", "count"]
names = ["Identity", "Location", "Yes/no", "Count"]
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.8), layout="constrained", width_ratios=[1, 1.3])
conditions = ["blank", "shuffled", "image_only"]
rows(a, ["Original", "Blank", "Shuffled", "Image only"], "a   Canonical validation", "Accuracy (%)")
for i, d in enumerate(controls.values()):
    point(a, i, estimate(scores(d)), ink)
    a.text(d["accuracy"] + 3, i, f"{d['accuracy']:.2f}", va="center")
a.set_xlim(0, 78)
rows(
    b,
    [f"{n}  ({canonical['per_type_accuracy'][t]['total']:,})" for t, n in zip(types, names)],
    "b   Change from original",
    "Accuracy difference (pp)",
)
b.axvline(0, ls=":", color=ink)
for j, (s, c) in enumerate(zip(conditions, [blue, orange, green])):
    for i, t in enumerate(types):
        mask = np.array([p["qtype"] == t for p in canonical["predictions"]])
        point(b, i + (j - 1) * 0.21, estimate(scores(controls[s]) - scores(canonical), mask), c)
    b.plot([], [], "o-", color=c, label=s.replace("_", " ").capitalize())
b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=3, frameon=False, fontsize=7, columnspacing=0.8)
save(
    fig,
    "02_controls",
    "95% image-cluster bootstrap intervals.  Paired within question.  Count has only 21 examples. Image only removes question input.",
)
fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.7), layout="constrained", sharex=True, sharey=True)
for ax, (k, d) in zip(axes.flat, {"Canonical": canonical, **runs}.items()):
    bins = [v for v in d["calibration"]["reliability_bins"] if v["count"]]
    ax.plot([0, 1], [0, 1], ":", color=ink, lw=0.8)
    for v in bins:
        x, y = v["confidence"], v["accuracy"]
        c = blue if y >= x else orange
        ax.plot([x, x], [x, y], color=c, lw=1)
        ax.scatter(x, y, s=5 + 65 * v["count"] / d["total"], color=c)
    ax.set(
        title=f"{k}  {100 * d['calibration']['ece']:.1f}%",
        xlim=(-0.05, 1.05),
        ylim=(-0.05, 1.05),
        xticks=[0, 0.5, 1],
        yticks=[0, 0.5, 1],
        aspect="equal",
    )
    if ax in axes[1]:
        ax.set_xlabel("Confidence")
    if ax in axes[:, 0]:
        ax.set_ylabel("Accuracy")
save(
    fig,
    "03_reliability",
    "Validation ECE beside each model.  Marker area increases with bin support.  Black indicates underconfidence, rust overconfidence.",
)
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.8), layout="constrained", width_ratios=[1.3, 1])
allruns = {"Canonical": canonical, **runs}
matrix = np.array([[d["per_type_accuracy"][t]["accuracy"] for t in types] for d in allruns.values()])
a.imshow(matrix, cmap="Greys", vmin=0, vmax=100, aspect="auto")
a.set(
    yticks=range(10), yticklabels=list(allruns), xticks=range(4), xticklabels=names, title="a   Validation accuracy (%)"
)
for i, row in enumerate(matrix):
    for j, x in enumerate(row):
        a.text(j, i, f"{x:.1f}", ha="center", va="center", color="white" if x > 56 else ink)
rows(b, list(allruns), "b   Share of all errors", "Percentage of incorrect answers")
start = np.zeros(10)
for j, c in enumerate(["#D5D2CB", orange, green, ink]):
    vals = np.array(
        [
            (d["per_type_accuracy"][types[j]]["total"] - d["per_type_accuracy"][types[j]]["correct"])
            / (d["total"] - d["correct"])
            * 100
            for d in allruns.values()
        ]
    )
    b.barh(range(10), vals, left=start, color=c, height=0.66, label=names[j])
    start += vals
b.set_xlim(0, 100)
b.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)
save(
    fig,
    "04_questions",
    "Validation support.  Identity 2,715    Location 409    Yes/no 3,114    Count 21.  Canonical uses a separate training protocol.",
)
pdf.close()
