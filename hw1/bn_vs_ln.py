import pickle, os, torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset

DATA_DIR = '/data/user23300128/shijue/data'
device = torch.device('cuda')

class CharDataset(Dataset):
    def __init__(self, samples, char2idx):
        self.samples = samples
        self.char2idx = char2idx
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        img, ch = self.samples[i]
        img = 255 - img
        img = torch.from_numpy(img).float().unsqueeze(0) / 255.0
        img = torch.nn.functional.interpolate(
            img.unsqueeze(0), size=(64, 64), mode='bilinear', align_corners=False
        ).squeeze(0)
        return img, self.char2idx[ch]

def make_model(norm_type, num_classes=500):
    def norm(c):
        if norm_type == 'bn':
            return nn.BatchNorm2d(c)
        else:
            return nn.GroupNorm(1, c)  # LayerNorm over C,H,W
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), norm(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), norm(64), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), norm(128), nn.ReLU(), nn.MaxPool2d(2),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, num_classes)
    )

def run(norm_type, bs, epochs=8):
    with open(os.path.join(DATA_DIR, 'train_subset.pkl'), 'rb') as f:
        tr = pickle.load(f)
    chars = sorted(set(c for _, c in tr))
    char2idx = {c: i for i, c in enumerate(chars)}
    ds = CharDataset(tr, char2idx)

    g = torch.Generator().manual_seed(42)
    idx = torch.randperm(len(ds), generator=g)
    tr_ds = Subset(ds, idx[:20000])
    val_ds = Subset(ds, idx[20000:22000])

    train_loader = DataLoader(tr_ds, batch_size=bs, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=2, pin_memory=True)

    model = make_model(norm_type).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    crit = nn.CrossEntropyLoss()

    for ep in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()

    model.eval()
    c = t = 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            _, p = model(x).max(1)
            c += (p == y).sum().item()
            t += y.size(0)
    acc = c / t
    print(f'{norm_type.upper():2s} bs={bs:3d} val_acc={acc:.4f}', flush=True)
    return acc

if __name__ == '__main__':
    results = {}
    for norm in ['bn', 'ln']:
        for bs in [8, 32, 128]:
            results[(norm, bs)] = run(norm, bs)
    print('\nSummary:')
    for k, v in results.items():
        print(k, round(v, 4))