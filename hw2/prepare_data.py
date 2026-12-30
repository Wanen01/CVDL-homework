import os, torch, numpy as np
from datasets import load_dataset
from torchvision import transforms, models
from PIL import Image

DATA_DIR = '/data/user23300128/CVDL2/data'
FEAT_DIR = os.path.join(DATA_DIR, 'feat')
os.makedirs(FEAT_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 冻结 ResNet18
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = torch.nn.Identity()
model = model.to(device).eval()

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

def cache_split(split, name):
    ds = load_dataset("jxie/flickr8k", split=split)
    feats = []
    caps = []
    with torch.no_grad():
        for i, item in enumerate(ds):
            img = item['image'].convert('RGB')
            x = tf(img).unsqueeze(0).to(device)
            f = model(x).squeeze(0).cpu().numpy()
            feats.append(f)
            caps.append([item[f'caption_{k}'] for k in range(5)])
            if (i+1) % 500 == 0:
                print(name, i+1, flush=True)
    np.save(os.path.join(FEAT_DIR, f'{name}_feats.npy'), np.stack(feats))
    with open(os.path.join(FEAT_DIR, f'{name}_caps.txt'), 'w') as f:
        for c in caps:
            f.write('\t'.join(c) + '\n')
    print(name, 'done', len(feats))

if __name__ == '__main__':
    cache_split('train', 'train')
    cache_split('test', 'test')