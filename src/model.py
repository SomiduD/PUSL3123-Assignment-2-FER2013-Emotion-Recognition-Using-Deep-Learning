import torch
import torch.nn as nn


class Residual(nn.Module):
    """Two convolutions with a skip connection (the ResNet idea)."""
    def __init__(self, channels, bn):
        super().__init__()
        def norm():
            return nn.BatchNorm2d(channels) if bn else nn.Identity()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1), norm(), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1), norm())

    def forward(self, x):
        return torch.relu(x + self.body(x))


class FERNet(nn.Module):
    def __init__(self, bn=False, dropout=0.0, residual=False, classes=7):
        super().__init__()

        def block(i, o):
            layers = [nn.Conv2d(i, o, 3, padding=1)]
            if bn:
                layers.append(nn.BatchNorm2d(o))
            layers.append(nn.ReLU())
            if residual:
                layers.append(Residual(o, bn))
            layers.append(nn.MaxPool2d(2))
            return nn.Sequential(*layers)

        # image size: 48 -> 24 -> 12 -> 6
        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 6 * 6, 256), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(256, classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def load_model(path, device="cpu"):
    """Rebuild a saved model with the same switches it was trained with."""
    ckpt = torch.load(path, map_location=device)
    model = FERNet(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state"])
    model.eval()
    return model, ckpt["classes"]
