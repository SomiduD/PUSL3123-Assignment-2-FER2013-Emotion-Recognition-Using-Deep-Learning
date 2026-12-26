"""Table and chart of all validation results. Run: python src/compare.py"""
import json
import re
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRICS = ["accuracy", "precision", "recall", "f1"]


def main():
    groups = {}  # runs named X_s1, X_s2 ... are repeats of X
    for path in sorted(Path("results").glob("*_val.json")):
        run = json.loads(path.read_text())
        base = re.sub(r"_s\d+$", "", run["name"])
        groups.setdefault(base, []).append(run)
    if not groups:
        raise SystemExit("No *_val.json files in results/. Run evaluate.py first.")

    lines = ["| Run | Seeds | Accuracy | Precision | Recall | F1 |",
             "| --- | --- | --- | --- | --- | --- |"]
    for name, runs in groups.items():
        cells = []
        for m in METRICS:
            values = [r[m] for r in runs]
            text = f"{statistics.mean(values):.3f}"
            if len(values) > 1:
                text += f" ± {statistics.stdev(values):.3f}"
            cells.append(text)
        lines.append(f"| {name} | {len(runs)} | " + " | ".join(cells) + " |")
    table = "\n".join(lines)
    print(table)
    Path("results/comparison.md").write_text(table + "\n", encoding="utf-8")

    names = list(groups)
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, m in enumerate(["accuracy", "f1"]):
        values = [statistics.mean(r[m] for r in groups[n]) for n in names]
        ax.bar([x + i * 0.4 for x in range(len(names))], values, 0.4, label=m)
    ax.set_xticks([x + 0.2 for x in range(len(names))], names)
    ax.set_ylim(0, 1)
    ax.legend()
    ax.set_title("Validation results")
    fig.tight_layout()
    fig.savefig("results/comparison.png", dpi=150)


if __name__ == "__main__":
    main()
