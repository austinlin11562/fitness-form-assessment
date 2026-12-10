import sys
import torch
import torch.nn as nn
import kagglehub
from pathlib import Path
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms as T

dev = "cuda" if torch.cuda.is_available() else "cpu"
norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

tf_train = T.Compose([T.RandomResizedCrop(224, scale=(0.7, 1.0)), T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor(), norm])
tf_eval = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), norm])


def get_data():
    if len(sys.argv) > 2:
        return Path(sys.argv[2])
    
    r = Path(kagglehub.dataset_download("hasyimabdillah/workoutexercises-images"))
    dirs = [p for p in r.rglob("*") if p.is_dir() and any(c.is_dir() for c in p.iterdir())]

    return max(dirs, key=lambda p: sum(c.is_dir() for c in p.iterdir())) if dirs else r


def build(n):
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Linear(m.fc.in_features, n)
    return m.to(dev)


def run(m, dl, opt=None):
    m.train(opt is not None)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    tot=0
    ok=0
    ls=0.0
    with torch.set_grad_enabled(opt is not None):
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            out = m(x)
            loss = crit(out, y)

            if opt:
                opt.zero_grad()
                loss.backward()
                opt.step()

            ls+= loss.item() * len(y)
            ok+= (out.argmax(1) == y).sum().item()
            tot += len(y)

    return ls / tot, ok / tot


def train(ep=10, bs=32):
    r = get_data()

    ds_tr = datasets.ImageFolder(r, tf_train)
    ds_va = datasets.ImageFolder(r, tf_eval)

    idx = torch.randperm(len(ds_tr), generator=torch.Generator().manual_seed(0)).tolist()
    cut = int(0.85 * len(idx))

    dl_tr = DataLoader(Subset(ds_tr, idx[:cut]), bs, shuffle=True, num_workers=4, pin_memory=True)
    dl_va = DataLoader(Subset(ds_va, idx[cut:]), bs, num_workers=4, pin_memory=True)

    m = build(len(ds_tr.classes))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ep)



    best = 0.0

    for e in range(ep):
        tl, ta = run(m, dl_tr, opt)
        vl, va = run(m, dl_va)
        sch.step()

        print(f"ep {e+1}/{ep} train {tl:.3f}/{ta:.3f} val {vl:.3f}/{va:.3f}")


        if va > best:
            best = va
            torch.save({"w": m.state_dict(), "cls": ds_tr.classes}, "exercise_cnn.pt")

    print(f"best val acc {best:.3f}")


def load(path="exercise_cnn.pt"):
    ck = torch.load(path, map_location=dev)
    m = build(len(ck["cls"]))
    m.load_state_dict(ck["w"])
    return m.eval(), ck["cls"]


@torch.no_grad()
def predict(img, m=None, cls=None, k=3):
    if m is None:
        m, cls = load()

    if not isinstance(img, Image.Image):
        img = Image.open(img)


    p = m(tf_eval(img.convert("RGB")).unsqueeze(0).to(dev)).softmax(1)[0]
    v, i = p.topk(k)

    return [(cls[j], round(s.item(), 3)) for s, j in zip(v, i)]


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "predict":
        print(predict(sys.argv[2]))
    else:
        train()
