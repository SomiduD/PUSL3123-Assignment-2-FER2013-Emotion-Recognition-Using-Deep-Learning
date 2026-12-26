import argparse
import time
from pathlib import Path

import cv2

from face import FaceDetector, open_camera
from model import load_model
from predict import predict
from smoothing import Smoother

GREEN, WHITE = (0, 255, 0), (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw(frame, box, classes, probs):
    x, y, w, h = box
    best = int(probs.argmax())
    cv2.rectangle(frame, (x, y), (x + w, y + h), GREEN, 2)
    cv2.putText(frame, f"{classes[best]} {probs[best].item():.0%}", (x, max(y - 8, 20)),
                FONT, 0.8, GREEN, 2)
    for i, (name, p) in enumerate(zip(classes, probs.tolist())):
        top = 40 + i * 24
        cv2.putText(frame, name, (10, top + 12), FONT, 0.5, WHITE, 1)
        cv2.rectangle(frame, (90, top), (90 + int(150 * p), top + 14), GREEN, -1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="checkpoints/final.pt")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--smooth", type=int, default=10, help="frames to average; 1 = off")
    args = p.parse_args()

    if not Path(args.model).exists():
        raise SystemExit(f"Model not found: {args.model}")
    model, classes = load_model(args.model)
    detector, camera = FaceDetector(), open_camera(args.camera)
    smoother = Smoother(args.smooth)
    last, shots = time.time(), 0

    while True:
        ok, frame = camera.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        box = detector.largest_face(gray)
        if box is None:
            smoother.reset()
            cv2.putText(frame, "No face detected", (10, 60), FONT, 0.7, WHITE, 2)
        else:
            draw(frame, box, classes, smoother.add(predict(model, gray, box)))

        now = time.time()
        cv2.putText(frame, f"{1 / max(now - last, 1e-6):.0f} FPS", (10, 25), FONT, 0.6, WHITE, 1)
        last = now

        cv2.imshow("Expression recognition", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            shots += 1
            cv2.imwrite(f"results/webcam_{shots}.png", frame)

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
