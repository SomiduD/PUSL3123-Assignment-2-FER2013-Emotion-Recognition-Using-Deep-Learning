import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report)

from data import get_loaders, get_test_loader
from model import load_model


def predict_all(model, loader, device):
    truth, preds = [], []
    with torch.no_grad():
        for x, y in loader:
            preds += model(x.to(device)).argmax(1).cpu().tolist()
            truth += y.tolist()
    return truth, preds


def plot_curves(name):
    with open(f"results/{name}.json") as f:
        h = json.load(f)["history"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key in zip(axes, ("loss", "acc")):
        ax.plot(h[f"train_{key}"], label="train")
        ax.plot(h[f"val_{key}"], label="validation")
        ax.set_xlabel("epoch")
        ax.set_title(f"{name} {key}")
        ax.legend()
    fig.tight_layout()
    fig.savefig(f"results/{name}_curves.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--data", default="data")
    p.add_argument("--split", choices=["val", "test"], default="val")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes = load_model(f"checkpoints/{args.name}.pt", device)
    if args.split == "val":
        loader = get_loaders(args.data)[1]
    else:
        loader = get_test_loader(args.data)[0]

    truth, preds = predict_all(model, loader, device)
    labels = list(range(len(classes)))
    report = classification_report(truth, preds, labels=labels, target_names=classes,
                                   output_dict=True, zero_division=0)
    print(classification_report(truth, preds, labels=labels, target_names=classes,
                                zero_division=0))
    summary = {
        "name": args.name, "split": args.split,
        "accuracy": accuracy_score(truth, preds),
        "precision": report["macro avg"]["precision"],
        "recall": report["macro avg"]["recall"],
        "f1": report["macro avg"]["f1-score"],
        "per_class": {c: report[c] for c in classes},
    }
    with open(f"results/{args.name}_{args.split}.json", "w") as f:
        json.dump(summary, f, indent=2)

    ConfusionMatrixDisplay.from_predictions(
        truth, preds, labels=labels, display_labels=classes, normalize="true",
        values_format=".2f", xticks_rotation=45, cmap="Blues")
    plt.title(f"{args.name} ({args.split})")
    plt.tight_layout()
    plt.savefig(f"results/{args.name}_{args.split}_confusion.png", dpi=150)
    plt.close()
    plot_curves(args.name)


if __name__ == "__main__":
    main()
