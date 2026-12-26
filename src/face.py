import cv2


class FaceDetector:
    def __init__(self):
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(path)

    def largest_face(self, gray):
        """Return (x, y, w, h) of the biggest face, or None."""
        faces = self.cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5,
                                              minSize=(60, 60))
        if len(faces) == 0:
            return None
        return max(faces, key=lambda f: f[2] * f[3])


def open_camera(index=0):
    camera = cv2.VideoCapture(index)
    if not camera.isOpened():
        raise SystemExit("Cannot open the webcam. Close other apps or try --camera 1.")
    return camera


if __name__ == "__main__":
    detector, camera = FaceDetector(), open_camera()
    while True:
        ok, frame = camera.read()
        if not ok:
            break
        box = detector.largest_face(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if box is not None:
            x, y, w, h = box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.imshow("Face test (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    camera.release()
    cv2.destroyAllWindows()
