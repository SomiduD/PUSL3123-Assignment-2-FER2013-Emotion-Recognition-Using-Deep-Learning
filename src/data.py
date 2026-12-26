
import hashlib

from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms as T
from sklearn.model_selection import train_test_split

SPLIT_SEED = 42  # fixed, so every experiment uses the same validation images

BASE = [T.Grayscale(), T.Resize((48, 48)), T.ToTensor(), T.Normalize([0.5], [0.5])]


def pixel_hash(path):
    with Image.open(path) as image:
        return hashlib.md5(image.convert("L").tobytes()).hexdigest()


def clean_indices(train_set, root):
    """Indices of training images that do not also appear in the test folder."""
    test_hashes = {pixel_hash(p) for p, _ in datasets.ImageFolder(f"{root}/test").samples}
    return [i for i, (p, _) in enumerate(train_set.samples) if pixel_hash(p) not in test_hashes]


def get_loaders(root="data", batch=64, augment=False, workers=2):
    """Return train loader, validation loader, class names and train labels."""
    aug = [T.RandomHorizontalFlip(), T.RandomRotation(10)] if augment else []
    train_full = datasets.ImageFolder(f"{root}/train", T.Compose(aug + BASE))
    val_full = datasets.ImageFolder(f"{root}/train", T.Compose(BASE))
    keep = clean_indices(train_full, root)
    print(f"Removed {len(train_full) - len(keep)} training images that also appear in test")
    train_idx, val_idx = train_test_split(
        keep, test_size=0.15,
        stratify=[train_full.targets[i] for i in keep], random_state=SPLIT_SEED)
    train_dl = DataLoader(Subset(train_full, train_idx), batch, shuffle=True, num_workers=workers)
    val_dl = DataLoader(Subset(val_full, val_idx), batch, num_workers=workers)
    train_targets = [train_full.targets[i] for i in train_idx]
    return train_dl, val_dl, train_full.classes, train_targets


def get_test_loader(root="data", batch=64, workers=2):
    test = datasets.ImageFolder(f"{root}/test", T.Compose(BASE))
    return DataLoader(test, batch, num_workers=workers), test.classes
