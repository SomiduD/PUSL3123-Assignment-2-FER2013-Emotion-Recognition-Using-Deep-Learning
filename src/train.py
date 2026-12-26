import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from data import get_loaders
from model import FERNet


def run_epoch(model, loader, loss_fn, device, optimiser=None):
    """One pass over the data. Trains only if an optimiser is given."""
    model.train(optimiser is not None)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(optimiser is not None):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = loss_fn(out, y)
            if optimiser:
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
            total_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            count += len(y)
    return total_loss / count, correct / count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--data", default="data")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--augment", action="store_true")
    p.add_argument("--bn", action="store_true")
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--class-weights", action="store_true")
    p.add_argument("--residual", action="store_true")
    p.add_argument("--lr-decay", type=float, default=1.0, help="multiply LR by this every 10 epochs")
    p.add_argument("--patience", type=int, default=0, help="early stopping; 0 = off")
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    train_dl, val_dl, classes, targets = get_loaders(args.data, args.batch, args.augment)
    config = {"bn": args.bn, "dropout": args.dropout, "residual": args.residual,
              "classes": len(classes)}
    model = FERNet(**config).to(device)

    weights = None
    if args.class_weights:
        from imbalance import class_weights
        weights = class_weights(targets, len(classes)).to(device)
    train_loss_fn = nn.CrossEntropyLoss(weight=weights)
    val_loss_fn = nn.CrossEntropyLoss()  # unweighted, comparable between runs

    optimiser = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                                weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimiser, step_size=10, gamma=args.lr_decay)

    Path("checkpoints").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best, wait = float("inf"), 0

    for epoch in range(1, args.epochs + 1):
        tl, ta = run_epoch(model, train_dl, train_loss_fn, device, optimiser)
        vl, va = run_epoch(model, val_dl, val_loss_fn, device)
        scheduler.step()
        for key, value in zip(history, (tl, ta, vl, va)):
            history[key].append(value)
        print(f"epoch {epoch:02d}  train {tl:.3f}/{ta:.3f}  val {vl:.3f}/{va:.3f}")

        if vl < best:
            best, wait = vl, 0
            torch.save({"state": model.state_dict(), "config": config, "classes": classes},
                       f"checkpoints/{args.name}.pt")
        else:
            wait += 1
            if args.patience and wait >= args.patience:
                print("Early stopping")
                break

    with open(f"results/{args.name}.json", "w") as f:
        json.dump({"args": vars(args), "history": history}, f, indent=2)


if __name__ == "__main__":
    main()
