import cv2
import torch


def preprocess(gray, box):
    x, y, w, h = box
    face = cv2.resize(gray[y:y + h, x:x + w], (48, 48), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(face).float() / 255.0
    return ((tensor - 0.5) / 0.5)[None, None]  # shape: 1 x 1 x 48 x 48


def predict(model, gray, box):
    """Return the probability of each class."""
    with torch.no_grad():
        return model(preprocess(gray, box)).softmax(1)[0]
