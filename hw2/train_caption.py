import os, pickle, time, math, numpy as np, torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from collections import Counter
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

DATA_DIR = '/data/user23300128/CVDL2/data/feat'
OUT_DIR = '/data/user23300128/CVDL2/outputs'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

PAD, BOS, EOS, UNK = 0, 1, 2, 3
PAD_W, BOS_W, EOS_W, UNK_W = '<pad>', '<bos>', '<eos>', '<unk>'

def load_caps(path):
    with open(path) as f:
        return [line.strip().split('\t') for line in f if line.strip()]

def build_vocab(caps, min_freq=2):
    cnt = Counter()
    for c in caps:
        for s in c:
            cnt.update(s.lower().split())
    vocab = {PAD_W: PAD, BOS_W: BOS, EOS_W: EOS, UNK_W: UNK}
    for w, c in cnt.items():
        if c >= min_freq:
            vocab[w] = len(vocab)
    return vocab

class CapDataset(Dataset):
    def __init__(self, feats, caps, vocab, max_len=20):
        self.feats = feats; self.caps = caps; self.vocab = vocab; self.max_len = max_len
    def __len__(self): return len(self.caps)
    def encode(self, s):
        ids = [BOS] + [self.vocab.get(w, UNK) for w in s.lower().split()[:self.max_len-2]] + [EOS]
        return ids
    def __getitem__(self, i):
        # 每图 5 句，训练时随机取一句
        s = self.caps[i][np.random.randint(len(self.caps[i]))]
        ids = self.encode(s)
        return torch.tensor(self.feats[i], dtype=torch.float32), torch.tensor(ids, dtype=torch.long)

def collate(batch):
    feats, seqs = zip(*batch)
    feats = torch.stack(feats)
    maxlen = max(len(s) for s in seqs)
    padded = torch.full((len(seqs), maxlen), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        padded[i, :len(s)] = s
    return feats, padded

class CaptionModel(nn.Module):
    def __init__(self, feat_dim, vocab_size, emb_dim=256, hid_dim=512, cell='rnn'):
        super().__init__()
        self.cell_type = cell
        self.fc_feat = nn.Linear(feat_dim, hid_dim)
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        if cell == 'rnn':
            self.rnn = nn.RNN(emb_dim, hid_dim, batch_first=True, nonlinearity='tanh')
        else:
            self.rnn = nn.LSTM(emb_dim, hid_dim, batch_first=True)
        self.fc_out = nn.Linear(hid_dim, vocab_size)
    def forward(self, feat, caps):
        h0 = torch.tanh(self.fc_feat(feat)).unsqueeze(0)  # 1,B,H
        emb = self.emb(caps[:, :-1])
        if self.cell_type == 'rnn':
            out, _ = self.rnn(emb, h0)
        else:
            out, _ = self.rnn(emb, (h0, torch.zeros_like(h0)))
        return self.fc_out(out)

def train_one(cell, train_loader, val_loader, vocab_size, feat_dim, epochs=10):
    model = CaptionModel(feat_dim, vocab_size, cell=cell).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss(ignore_index=PAD)

    tr_hist, val_hist = [], []
    best_val = 1e9; best_ep = 0; t0 = time.time()
    for ep in range(epochs):
        model.train(); tl = 0; n = 0
        for feat, caps in train_loader:
            feat, caps = feat.to(device), caps.to(device)
            out = model(feat, caps)  # B,L-1,V
            target = caps[:, 1:]
            loss = crit(out.reshape(-1, out.size(-1)), target.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            tl += loss.item() * caps.size(0); n += caps.size(0)
        tr_loss = tl / n

        model.eval(); vl = 0; vn = 0
        with torch.no_grad():
            for feat, caps in val_loader:
                feat, caps = feat.to(device), caps.to(device)
                out = model(feat, caps)
                target = caps[:, 1:]
                loss = crit(out.reshape(-1, out.size(-1)), target.reshape(-1))
                vl += loss.item() * caps.size(0); vn += caps.size(0)
        val_loss = vl / vn
        tr_hist.append(tr_loss); val_hist.append(val_loss)
        if val_loss < best_val:
            best_val = val_loss; best_ep = ep + 1
            torch.save(model.state_dict(), os.path.join(OUT_DIR, f'{cell}_best.pt'))
        print(f'{cell} ep{ep+1}/{epochs} train_loss={tr_loss:.4f} val_loss={val_loss:.4f}', flush=True)

    epoch_time = (time.time() - t0) / epochs
    return model, n_params, tr_hist, val_hist, best_val, best_ep, epoch_time

def greedy_decode(model, feat, idx2word, max_len=20):
    model.eval()
    h = torch.tanh(model.fc_feat(feat)).unsqueeze(0)
    if model.cell_type == 'lstm':
        state = (h, torch.zeros_like(h))
    else:
        state = h
    inp = torch.tensor([[BOS]], dtype=torch.long, device=device)
    words = []
    with torch.no_grad():
        for _ in range(max_len):
            emb = model.emb(inp)
            if model.cell_type == 'rnn':
                out, state = model.rnn(emb, state)
            else:
                out, state = model.rnn(emb, (state[0], state[1]))
            logit = model.fc_out(out[:, -1, :])
            idx = logit.argmax(1).item()
            if idx == EOS: break
            if idx not in (PAD, BOS):
                words.append(idx2word[idx])
            inp = torch.tensor([[idx]], dtype=torch.long, device=device)
    return ' '.join(words)

def eval_bleu(model, feats, caps, idx2word):
    model.eval()
    refs_all, hyps_all = [], []
    t0 = time.time()
    for i, feat in enumerate(feats):
        f = torch.tensor(feat, dtype=torch.float32, device=device).unsqueeze(0)
        hyp = greedy_decode(model, f, idx2word)
        hyps_all.append(hyp.split())
        refs_all.append([c.lower().split() for c in caps[i]])
    infer_time = (time.time() - t0) / len(feats)
    sm = SmoothingFunction().method1
    bleu1 = corpus_bleu(refs_all, hyps_all, weights=(1,0,0,0), smoothing_function=sm)
    bleu4 = corpus_bleu(refs_all, hyps_all, weights=(0.25,0.25,0.25,0.25), smoothing_function=sm)
    return bleu1, bleu4, infer_time, hyps_all

if __name__ == '__main__':
    train_feats = np.load(os.path.join(DATA_DIR, 'train_feats.npy'))
    test_feats = np.load(os.path.join(DATA_DIR, 'test_feats.npy'))
    train_caps = load_caps(os.path.join(DATA_DIR, 'train_caps.txt'))
    test_caps = load_caps(os.path.join(DATA_DIR, 'test_caps.txt'))
    feat_dim = train_feats.shape[1]

    vocab = build_vocab(train_caps, min_freq=2)
    idx2word = {i: w for w, i in vocab.items()}
    print('vocab:', len(vocab), 'feat_dim:', feat_dim)

    # 从 train 切 10% 做验证
    n = len(train_caps); idx = np.random.RandomState(42).permutation(n)
    val_idx, tr_idx = idx[:n//10], idx[n//10:]
    tr_ds = CapDataset(train_feats[tr_idx], [train_caps[i] for i in tr_idx], vocab)
    val_ds = CapDataset(train_feats[val_idx], [train_caps[i] for i in val_idx], vocab)
    train_loader = DataLoader(tr_ds, batch_size=64, shuffle=True, collate_fn=collate, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, collate_fn=collate, num_workers=2)

    for cell in ['rnn', 'lstm']:
        print(f'\n===== {cell.upper()} =====')
        model, n_params, tr_hist, val_hist, best_val, best_ep, epoch_time = train_one(
            cell, train_loader, val_loader, len(vocab), feat_dim, epochs=10)
        model.load_state_dict(torch.load(os.path.join(OUT_DIR, f'{cell}_best.pt')))
        b1, b4, infer_t, hyps = eval_bleu(model, test_feats, test_caps, idx2word)
        print(f'{cell} params={n_params} best_ep={best_ep} best_val={best_val:.4f} '
              f'B1={b1:.4f} B4={b4:.4f} ep_time={epoch_time:.2f}s infer={infer_t*1000:.2f}ms')
        with open(os.path.join(OUT_DIR, f'{cell}_hist.txt'), 'w') as f:
            f.write('tr=' + ','.join(map(str, tr_hist)) + '\n')
            f.write('val=' + ','.join(map(str, val_hist)) + '\n')
        with open(os.path.join(OUT_DIR, f'{cell}_test_hyps.txt'), 'w') as f:
            for i, h in enumerate(hyps):
                f.write(f'{i}\t{" ".join(h)}\n')