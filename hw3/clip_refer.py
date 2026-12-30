import os, json, torch, cv2, numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

DATA_DIR = '/data/user23300128/CVDL3/data'
OUT_DIR = '/data/user23300128/CVDL3/outputs'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model_name = "openai/clip-vit-base-patch32"
model = CLIPModel.from_pretrained(model_name).to(device).eval()
processor = CLIPProcessor.from_pretrained(model_name)

def build_inputs(img, bbox_xyxy, mode='crop', pad=8):
    x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
    H, W = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    if mode == 'crop':
        x1p, y1p = max(0, x1-pad), max(0, y1-pad)
        x2p, y2p = min(W, x2+pad), min(H, y2+pad)
        crop = img[y1p:y2p, x1p:x2p]
        return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    else:
        blur = cv2.GaussianBlur(img, (51, 51), 0)
        out = blur.copy()
        out[y1:y2, x1:x2] = img[y1:y2, x1:x2]
        return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))

def clip_scores(pil_imgs, text):
    inputs = processor(text=[text], images=pil_imgs, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        out = model(**inputs)
    # image-text cosine
    img_emb = out.image_embeds
    txt_emb = out.text_embeds
    img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
    txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True)
    scores = (img_emb @ txt_emb.T).squeeze(-1).cpu().numpy()
    return scores

def run(mode='crop'):
    correct = total = 0
    results = []
    for fn in sorted(os.listdir(os.path.join(DATA_DIR, 'annots'))):
        if not fn.endswith('.json'): continue
        with open(os.path.join(DATA_DIR, 'annots', fn)) as f:
            ann = json.load(f)
        img = cv2.imread(os.path.join(DATA_DIR, 'images', ann['image']))
        objs = ann['objects']
        pil_imgs = [build_inputs(img, o['bbox_xyxy'], mode=mode) for o in objs]
        for ref in ann['refs']:
            scores = clip_scores(pil_imgs, ref['text'])
            pred_id = int(np.argmax(scores))
            ok = (pred_id == ref['target_id'])
            correct += ok; total += 1
            results.append((fn, ref['text'], ref['target_id'], pred_id, ok))
            print(f"{fn} [{mode}] '{ref['text']}' target={ref['target_id']} pred={pred_id} {'OK' if ok else 'FAIL'}")
    acc = correct / total if total else 0
    print(f"\n[{mode}] accuracy = {correct}/{total} = {acc:.4f}")
    return acc, results

if __name__ == '__main__':
    for mode in ['crop', 'blur']:
        acc, results = run(mode)
        with open(os.path.join(OUT_DIR, f'clip_{mode}_results.json'), 'w') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
            