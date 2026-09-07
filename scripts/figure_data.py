"""Validate saved PathVQA evaluations before building publication panels."""

import json
from collections import Counter
from pathlib import Path


def read_evaluation(path: Path) -> dict:
    data = json.loads(path.read_text())
    rows = data["predictions"]
    correct = sum(row["correct"] for row in rows)
    if data["split"] != "val" or len(rows) != 6259 or data["total"] != len(rows):
        raise ValueError(f"{path}: expected full validation predictions")
    if correct != data["correct"] or abs(data["accuracy"] - 100 * correct / len(rows)) > 1e-6:
        raise ValueError(f"{path}: inconsistent accuracy")
    if len({row["row_index"] for row in rows}) != len(rows):
        raise ValueError(f"{path}: repeated question indices")
    if len({row["image_cluster_id"] for row in rows}) != 832:
        raise ValueError(f"{path}: unexpected image cluster count")
    support = Counter(row["qtype"] for row in rows)
    hits = Counter(row["qtype"] for row in rows if row["correct"])
    for name, group in data["per_type_accuracy"].items():
        if group["total"] != support[name] or group["correct"] != hits[name]:
            raise ValueError(f"{path}: inconsistent {name} counts")
    return data
