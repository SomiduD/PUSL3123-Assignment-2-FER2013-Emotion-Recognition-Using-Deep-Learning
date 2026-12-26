from collections import Counter

import torch


def class_weights(targets, num_classes):
    """weight = total / (num_classes * images_in_class)"""
    counts = Counter(targets)
    total = len(targets)
    return torch.tensor([total / (num_classes * counts[c]) for c in range(num_classes)],
                        dtype=torch.float32)
