import os
import sys
import cv2
import torch
import torch.nn as nn
from collections import deque, Counter
from PIL import Image
from torchvision import models, transforms as T

dev = "cuda" if torch.cuda.is_available() else "cpu"

tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
here = os.path.dirname(os.path.abspath(__file__))


class ExerciseClassifier:
    def __init__(self, path=os.path.join(here, "exercise_cnn.pt"), every=15, votes=5):
        ck = torch.load(path, map_location=dev)

        self.cls = ck["cls"]
        self.m = models.resnet18(weights=None)
        self.m.fc = nn.Linear(self.m.fc.in_features, len(self.cls))
        self.m.load_state_dict(ck["w"])
        self.m.to(dev).eval()
        self.every = every
        self.votes = deque(maxlen=votes)
        self.n = 0
        self.label = None
        self.conf = 0.0

    @torch.no_grad()
    def predict(self, img, k=3):
        if isinstance(img, str):
            img = Image.open(img)
        elif not isinstance(img, Image.Image):
            img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        p = self.m(tf(img.convert("RGB")).unsqueeze(0).to(dev)).softmax(1)[0]
        v,i = p.topk(k)
        return [(self.cls[j], round(s.item(), 3)) for s, j in zip(v, i)]

    def update(self, frame):
        if self.n % self.every == 0:
            lbl, c = self.predict(frame, k=1)[0]
            self.votes.append(lbl)
            self.label = Counter(self.votes).most_common(1)[0][0]
            self.conf = c
        self.n += 1
        return self.label, self.conf


def run(src=0, show=True):
    clf = ExerciseClassifier()
    cap = cv2.VideoCapture(src)

    last = None
    while cap.isOpened():

        ok, frame = cap.read()
        if not ok:
            break
        lbl, c = clf.update(frame)

        if lbl != last:
            print(f"exercise: {lbl} ({c:.0%})")
            last = lbl
        if show:
            cv2.putText(frame, f"{lbl} ({c:.0%})", (30, 60), cv2.FONT_HERSHEY_DUPLEX, 1, (255, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow("Exercise", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    return last


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else "0"

    if a.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp")):
        print(ExerciseClassifier().predict(a))
    else:
        run(int(a) if a.isdigit() else a)
