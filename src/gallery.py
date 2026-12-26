import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from data import get_loaders
from model import load_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--data", default="data")
    args = p.parse_args()

    model, classes = load_model(f"checkpoints/{args.name}.pt")
    wrong = []
    with torch.no_grad():
        for x, y in get_loaders(args.data)[1]:
            conf, pred = model(x).softmax(1).max(1)
            wrong += [(c.item(), x[i, 0], y[i].item(), pred[i].item())
                      for i, c in enumerate(conf) if pred[i] != y[i]]
    wrong.sort(key=lambda item: item[0], reverse=True)  # most confident mistakes first

    fig, axes = plt.subplots(4, 4, figsize=(9, 10))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (conf, image, true, pred) in zip(axes.flat, wrong):
        ax.imshow(image, cmap="gray")
        ax.set_title(f"true {classes[true]}\npred {classes[pred]} {conf:.0%}", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"results/{args.name}_mistakes.png", dpi=150)


if __name__ == "__main__":
    main()
