from collections import deque

import torch


class Smoother:
    def __init__(self, size=10):
        self.history = deque(maxlen=size)

    def add(self, probs):
        self.history.append(probs)
        return torch.stack(list(self.history)).mean(0)

    def reset(self):
        self.history.clear()
