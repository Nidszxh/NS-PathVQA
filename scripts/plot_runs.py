"""Run from repository root to rebuild the offline PathVQA figure atlas."""

import json
import re
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

root = Path("outputs")
out = root / "figures" / "atlas"
out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
        "pdf.fonttype": 42,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.prop_cycle": plt.cycler(color=["#006D80", "#CB5826", "#55439A", "#658921", "#AD397C"]),
    }
)
pages = []
pdf = PdfPages(out / "report.pdf")


def panel(title, n=1, m=1, h=6):
    fig, axes = plt.subplots(n, m, figsize=(11, h), layout="constrained", squeeze=False)
    fig.suptitle(title, fontsize=16, fontweight="bold", color="#14354B")
    return axes.ravel()


def save(name, note):
    fig = plt.gcf()
    fig.supxlabel(note, fontsize=9, color="#405468")
    pdf.savefig(fig)
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    pages.append(name)
    plt.close(fig)


def heat(ax, rows, cols, data, title, limit=100):
    ax.imshow(data, aspect="auto", vmin=0, vmax=limit, cmap="Blues")
    ax.set(xticks=range(len(cols)), xticklabels=cols, yticks=range(len(rows)), yticklabels=rows, title=title)
    if max(map(len, cols)) > 8:
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    for i, row in enumerate(data):
        for j, x in enumerate(row):
            ax.text(
                j,
                i,
                f"{x:.1f}" if np.isfinite(x) else "–",
                ha="center",
                va="center",
                color="white" if x > limit * 0.55 else "#15374B",
            )


def intervals(data, title):
    ax = panel(title)[0]
    for i, (label, d) in enumerate(data.items()):
        ci = d["accuracy_ci"]
        ax.plot([ci["lower"], ci["upper"]], [i, i], lw=2, color="#006D80")
        ax.scatter(d["accuracy"], i, color="#14354B")
        ax.text(ci["upper"] + 0.4, i, f"{d['accuracy']:.2f}", va="center")
    ax.set(yticks=range(len(data)), yticklabels=list(data), xlabel="Accuracy (%)")
    ax.invert_yaxis()
    ax.margins(x=0.12)
    ax.grid(axis="x", alpha=0.2)


def read(p):
    return json.loads(p.read_text())


runs = {}
for p in sorted(root.glob("*.json")):
    d = read(p)
    if "best_val_acc" in d:
        runs[p.stem.replace("ablation_", "").replace("_seed_42", "").replace("_", " ")] = d
ax = panel("PathVQA   /   Training records", h=7)[0]
keys = ["best_val_acc", "best_val_epoch", "gpu_hours", "peak_vram_mb"]
for i, (name, d) in enumerate(runs.items()):
    ax.barh(i, d["best_val_acc"], color="#006D80")
    for x, k in zip([64, 76, 88, 102], keys):
        v = d.get(k, d["resources"].get(k))
        ax.text(x, i, f"{v:.2f}" if v is not None else "–", va="center")
for x, t in zip([64, 76, 88, 102], ["Val %", "Epoch", "GPU h", "MB"]):
    ax.text(x, -1, t, weight="bold")
ax.set(yticks=range(len(runs)), yticklabels=list(runs), xlim=(0, 112), ylim=(len(runs), -1.6), xticks=[])
save(
    "training",
    "Best validation accuracy • Historical and diagnostic protocols vary. Memory is peak VRAM. Dashes indicate missing records.",
)
abl = {p.parent.name.replace("_", " "): read(p) for p in sorted(root.glob("ablations/*/seed_*_val.json"))}
intervals(abl, "Ablations   /   Validation accuracy")
save("ablation", "95% image-cluster bootstrap intervals • Seed 42 only • J and K have no saved evaluations.")
models = {"Canonical": "canonical_seed42", "Retained": "final_repro"}
main = {f"{name} {s}": read(root / f"{stem}_{s}.json") for name, stem in models.items() for s in ["val", "test"]}
intervals(main, "Checkpoint performance   /   Recorded splits")
save("checkpoints", "95% image-cluster bootstrap intervals • Each split evaluated separately.")
controls = {
    f"{name} {p.stem[4:]}": read(p)
    for name, stem in models.items()
    for p in sorted((root / (stem.replace("_repro", "") + "_image_dependence")).glob("val_*.json"))
    if "predictions" in read(p)
}
intervals(controls, "Image controls   /   Validation accuracy")
save(
    "controls", "95% image-cluster bootstrap intervals for individual scores • Image only removes question information."
)
data = abl | main | {k: v for k, v in controls.items() if not k.endswith("actual")}
types = list(main["Canonical val"]["per_type_accuracy"])
ax = panel("Question types   /   Accuracy (%)", h=8)[0]
heat(
    ax,
    data,
    types,
    [[d["per_type_accuracy"].get(t, {}).get("accuracy", np.nan) for t in types] for d in data.values()],
    "",
)
save(
    "types",
    "Validation support   •   "
    + "     ".join(f"{t}  {v['total']}" for t, v in main["Canonical val"]["per_type_accuracy"].items()),
)
axes = panel("Confidence calibration   /   Reliability diagrams", 4, 5, 10)
for ax, (name, d) in zip(axes, data.items()):
    bins = [b for b in d["calibration"]["reliability_bins"] if b["count"]]
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins], "o-", ms=3)
    ax.set(title=name.split()[0] if name in abl else name, xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
    ax.text(0.05, 0.82, f"ECE {d['calibration']['ece']:.3f}", transform=ax.transAxes)
for ax in axes[len(data) :]:
    ax.remove()
save(
    "calibration",
    "Horizontal  •  Mean confidence      Vertical  •  Observed accuracy      Dashed  •  Perfect calibration      A–I use seed 42.",
)


def short(k):
    return k.split()[0] if k in abl else k


left, right = panel("Prediction diagnostics   /   Confidence and errors", 1, 2, 8)
heat(
    left,
    [short(k) for k in data],
    [str(i) for i in range(10)],
    [[100 * b["count"] / d["total"] for b in d["calibration"]["reliability_bins"]] for d in data.values()],
    "QA share (%) by confidence bin",
)
categories = ["parsing", "execution", "perception"]
heat(
    right,
    [short(k) for k in data],
    categories,
    [[100 * d["failure_taxonomy"]["failure_ratios"].get(c, 0) for c in categories] for d in data.values()],
    "Share of errors (%)",
)
save("errors", "Bin 0 covers 0–10% confidence. Failure labels are automated heuristics. A–I use validation data.")
for split in ["val", "test"]:
    subset = (abl if split == "val" else {}) | {k: v for k, v in main.items() if k.endswith(split)}
    rows = [d["predictions"] for d in subset.values()]
    assert all(
        [(r["row_index"], r["gold_answer_raw"]) for r in row]
        == [(r["row_index"], r["gold_answer_raw"]) for r in rows[0]]
        for row in rows
    )
    names = [short(k) for k in subset]
    pred = np.array([[r["predicted_answer"] for r in row] for row in rows], dtype=object)
    correct = np.array([[r["correct"] for r in row] for row in rows])
    a, b = panel(f"Paired predictions   /   {split}", 1, 2)
    heat(a, names, names, [[100 * np.mean(x == y) for y in pred] for x in pred], "Answer agreement (%)")
    heat(
        b,
        names,
        names,
        [[100 * np.mean(x & ~y) for y in correct] for x in correct],
        "Row correct, column wrong (%)",
        30,
    )
    save("paired_" + split, "Aligned by question row and verified gold answer • All percentages use the full split.")
for name, d in main.items():
    if "qtype_confusion" in d:
        q = d["qtype_confusion"]
        mat = np.array(q["matrix"], float)
        ax = panel(name + "   /   Question routing")[0]
        heat(
            ax,
            q["labels"],
            q["labels"],
            100 * mat / np.where(mat.sum(1, keepdims=True), mat.sum(1, keepdims=True), np.nan),
            "Row percentages",
        )
        save(
            name.replace(" ", "_"),
            "Rows show reference types and columns show predicted types. Dashes indicate empty rows.",
        )


def curves(label, series, xlabel):
    axes = panel(label, 1, 2, 4)
    for ax, metric in zip(axes, ["Loss", "Accuracy (%)"]):
        for key, (x, y) in series.items():
            ax.plot(x, y[metric], ".-", label=key, ms=3)
        ax.set(title=metric, xlabel=xlabel)
        ax.legend()
    save(label.replace(" ", "_"), "Each trace ends at its last recorded observation.")


for p in sorted(Path("logs").glob("*/train.log")):
    series = {}
    for phase in ["Train", "Val"]:
        values = re.findall(phase + r" Loss=([\d.]+), Acc=([\d.]+)", p.read_text())
        loss, acc = np.array(values, float).T
        series[phase] = (range(len(loss)), {"Loss": loss, "Accuracy (%)": acc})
    curves(p.parent.name, series, "Epoch index")
for i, p in enumerate(sorted(Path("logs").glob("*/*/events*")), 1):
    events = EventAccumulator(str(p), size_guidance={"scalars": 0}).Reload()
    axes = panel(f"{p.parts[1]}   /   Trace {i:02}", 2, 2)
    for ax, key in zip(axes, ["train/loss", "train/acc", "val/loss", "val/acc"]):
        ax.set(title=key, xlabel="Training step" if key.startswith("train") else "Epoch index")
        if key in events.Tags()["scalars"]:
            ax.xaxis.get_major_locator().set_params(integer=True)
            points = events.Scalars(key)
            ax.plot([e.step for e in points], [e.value for e in points], ".-", ms=3)
        else:
            ax.set_axis_off()
            ax.text(0.5, 0.5, "No validation samples recorded", ha="center")
    save(
        f"trace_{i:02}",
        "TensorBoard samples • Seed 7 is diagnostic. Separate event files can include interrupted attempts.",
    )
pdf.close()
(out / "index.html").write_text(
    '<title>PathVQA | Run atlas</title><style>body{background:#edf2f5;margin:auto;max-width:1120px;font:16px system-ui;color:#14354b}img{width:100%;margin:12px 0}a{color:#006d80}</style><h1>PathVQA / Run atlas</h1><a href="report.pdf">Full PDF</a>'
    + "".join(
        f'<p><a href="{n}.pdf">{n.replace("_", " ")} • PDF</a><a href="{n}.png"><img loading="lazy" alt="{n}" src="{n}.png"></a>'
        for n in pages
    )
)
print(len(pages))
