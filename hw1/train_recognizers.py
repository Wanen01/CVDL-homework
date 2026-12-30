import pickle, time, os, numpy as np, torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from models import PlainCNN, ResCNN, DSConvCNN

DATA_DIR = '/data/user23300128/shijue/data'
OUT_DIR = '/data/user23300128/shijue/outputs'
os.makedirs(OUT_DIR, exist_ok=True)

class CharDataset(Dataset):
    def __init__(self, samples, char2idx):
        self.samples = samples
        self.char2idx = char2idx
    def __len__(self): return len(self.samples)
    def __getitem__(self, i):
        img, ch = self.samples[i]
        # 反色 -> 字白底黑，训练用 255-img；归一化
        img = 255 - img
        img = torch.from_numpy(img).float().unsqueeze(0) / 255.0
        img = torch.nn.functional.interpolate(img.unsqueeze(0), size=(64, 64), mode='bilinear', align_corners=False).squeeze(0)
        return img, self.char2idx[ch]

def main():
    with open(os.path.join(DATA_DIR, 'train_subset.pkl'), 'rb') as f:
        train_samples = pickle.load(f)
    with open(os.path.join(DATA_DIR, 'test_subset.pkl'), 'rb') as f:
        test_samples = pickle.load(f)

    chars = sorted(set(c for _, c in train_samples))
    char2idx = {c: i for i, c in enumerate(chars)}
    num_classes = len(chars)
    print('num_classes:', num_classes)

    train_ds = CharDataset(train_samples, char2idx)
    test_ds = CharDataset(test_samples, char2idx)

    # 从 train 切 10% 做 val
    n = len(train_ds)
    idx = torch.randperm(n)
    val_idx, tr_idx = idx[:n//10], idx[n//10:]
    tr_ds = torch.utils.data.Subset(train_ds, tr_idx)
    val_ds = torch.utils.data.Subset(train_ds, val_idx)

    batch_size = 128
    train_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    device = torch.device('cuda')
    models_dict = {'plain': PlainCNN(num_classes), 'res': ResCNN(num_classes), 'dsconv': DSConvCNN(num_classes)}

    for name, model in models_dict.items():
        print(f'\n===== Training {name} =====')
        model = model.to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print('params:', n_params)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
        epochs = 40
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40)

        best_val = 0.0; best_epoch = 0
        tr_errs, val_errs = [], []
        t0 = time.time()
        for ep in range(epochs):
            model.train()
            correct = total = 0
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                out = model(x)
                loss = criterion(out, y)
                loss.backward()
                optimizer.step()
                _, pred = out.max(1)
                correct += (pred == y).sum().item()
                total += y.size(0)
            tr_err = 1 - correct / total
            scheduler.step()

            model.eval()
            vc = vt = 0
            with torch.no_grad():
                for x, y in val_loader:
                    x, y = x.to(device), y.to(device)
                    out = model(x)
                    _, pred = out.max(1)
                    vc += (pred == y).sum().item()
                    vt += y.size(0)
            val_err = 1 - vc / vt
            tr_errs.append(tr_err); val_errs.append(val_err)
            if 1 - val_err > best_val:
                best_val = 1 - val_err; best_epoch = ep + 1
                torch.save(model.state_dict(), os.path.join(OUT_DIR, f'{name}_best.pt'))
            print(f'epoch {ep+1}/{epochs} train_err={tr_err:.4f} val_err={val_err:.4f}')

        epoch_time = (time.time() - t0) / epochs
        # test
        model.load_state_dict(torch.load(os.path.join(OUT_DIR, f'{name}_best.pt')))
        model.eval()
        tc = tt = 0
        t_infer = time.time()
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                _, pred = out.max(1)
                tc += (pred == y).sum().item()
                tt += y.size(0)
        infer_time = time.time() - t_infer
        test_acc = tc / tt
        single_infer_ms = infer_time / tt * 1000

        with open(os.path.join(OUT_DIR, f'{name}_metrics.txt'), 'w') as f:
            f.write(f'params={n_params}\n')
            f.write(f'best_val_acc={best_val:.4f}\n')
            f.write(f'best_epoch={best_epoch}\n')
            f.write(f'test_acc={test_acc:.4f}\n')
            f.write(f'epoch_time_s={epoch_time:.2f}\n')
            f.write(f'single_infer_ms={single_infer_ms:.4f}\n')
            f.write('tr_errs=' + ','.join(map(str, tr_errs)) + '\n')
            f.write('val_errs=' + ','.join(map(str, val_errs)) + '\n')
        print(f'{name} done: best_val={best_val:.4f}, test_acc={test_acc:.4f}, epoch_time={epoch_time:.2f}s')

if __name__ == '__main__':
    main()