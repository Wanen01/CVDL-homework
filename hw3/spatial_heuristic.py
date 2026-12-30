import os, json, re, torch, cv2, numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

DATA_DIR = '/data/user23300128/CVDL3/data'
OUT_DIR = '/data/user23300128/CVDL3/outputs'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

def bbox_center(b):
    x1,y1,x2,y2 = b
    return ((x1+x2)/2, (y1+y2)/2)

def bbox_area(b):
    return (b[2]-b[0])*(b[3]-b[1])

def rule_filter(ref_text, objects):
    """根据文本里的空间词，返回候选 id 列表；无规则命中返回全部"""
    t = ref_text.lower()
    n = len(objects)
    ids = list(range(n))
    cs = [bbox_center(o['bbox_xyxy']) for o in objects]
    areas = [bbox_area(o['bbox_xyxy']) for o in objects]

    def topk_by(key, k=1, reverse=False):
        order = sorted(ids, key=key, reverse=reverse)
        return order[:k]

    # second from right
    if 'second from right' in t or '2nd person from right' in t or '2nd from right' in t:
        order = sorted(ids, key=lambda i: cs[i][0], reverse=True)
        return order[1:2]
    # second from left
    if 'second from left' in t:
        order = sorted(ids, key=lambda i: cs[i][0])
        return order[1:2]
    # far right / right / on right
    if any(w in t for w in ['far right', 'on right', ' right', 'right ']):
        return topk_by(lambda i: cs[i][0], 1, reverse=True)
    if any(w in t for w in ['far left', 'on left', ' left', 'left ']):
        return topk_by(lambda i: cs[i][0], 1)
    # top / bottom
    if 'top' in t:
        return topk_by(lambda i: cs[i][1], 1)
    if 'bottom' in t:
        return topk_by(lambda i: cs[i][1], 1, reverse=True)
    # middle / between
    if 'middle' in t or 'between' in t:
        cx_all = np.mean([c[0] for c in cs]); cy_all = np.mean([c[1] for c in cs])
        order = sorted(ids, key=lambda i: (cs[i][0]-cx_all)**2 + (cs[i][1]-cy_all)**2)
        return order[:2]
    # closest to camera / close to us
    if 'closest to camera' in t or 'close to us' in t:
        return topk_by(lambda i: areas[i], 1, reverse=True)
    # in back / behind
    if 'in back' in t or 'behind' in t:
        return topk_by(lambda i: cs[i][1], 1)
    # large / big
    if 'large' in t or 'big' in t:
        return topk_by(lambda i: areas[i], 1, reverse=True)
    # small
    if 'small' in t:
        return topk_by(lambda i: areas[i], 1)
    return ids

def build_inputs(img, bbox, mode='blur', pad=8):
    x1,y1,x2,y2 = [int(round(v)) for v in bbox]
    H,W = img.shape[:2]
    x1,y1 = max(0,x1), max(0,y1); x2,y2 = min(W,x2), min(H,y2)
    if mode == 'crop':
        x1p,y1p = max(0,x1-pad), max(0,y1-pad)
        x2p,y2p = min(W,x2+pad), min(H,y2+pad)
        crop = img[y1p:y2p, x1p:x2p]
        return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    blur = cv2.GaussianBlur(img, (51,51), 0)
    out = blur.copy(); out[y1:y2, x1:x2] = img[y1:y2, x1:x2]
    return Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))

def clip_scores(pil_imgs, text):
    inputs = processor(text=[text], images=pil_imgs, return_tensors="pt", padding=True).to(device)
    with torch.no_grad():
        out = model(**inputs)
    ie = out.image_embeds / out.image_embeds.norm(dim=-1, keepdim=True)
    te = out.text_embeds / out.text_embeds.norm(dim=-1, keepdim=True)
    return (ie @ te.T).squeeze(-1).cpu().numpy()

def evaluate(use_rule, mode='blur'):
    correct = total = 0
    details = []
    for fn in sorted(os.listdir(os.path.join(DATA_DIR,'annots'))):
        if not fn.endswith('.json'): continue
        with open(os.path.join(DATA_DIR,'annots',fn)) as f:
            ann = json.load(f)
        img = cv2.imread(os.path.join(DATA_DIR,'images',ann['image']))
        objs = ann['objects']
        for ref in ann['refs']:
            cand_ids = rule_filter(ref['text'], objs) if use_rule else list(range(len(objs)))
            pil_imgs = [build_inputs(img, objs[i]['bbox_xyxy'], mode=mode) for i in cand_ids]
            scores = clip_scores(pil_imgs, ref['text'])
            pred_id = cand_ids[int(np.argmax(scores))]
            ok = (pred_id == ref['target_id'])
            correct += ok; total += 1
            details.append({
                'file': fn, 'ref': ref['text'], 'target': ref['target_id'],
                'cand_ids': cand_ids, 'pred': pred_id, 'ok': ok
            })
    acc = correct/total if total else 0
    print(f"rule={use_rule} mode={mode} acc={correct}/{total}={acc:.4f}")
    return acc, details

if __name__ == '__main__':
    res = {}
    for use_rule in [False, True]:
        for mode in ['crop', 'blur']:
            acc, details = evaluate(use_rule, mode)
            key = f"{'rule' if use_rule else 'clip'}_{mode}"
            res[key] = acc
            with open(os.path.join(OUT_DIR, f"refer_{key}_details.json"), 'w') as f:
                json.dump(details, f, ensure_ascii=False, indent=2)
    print("\nSummary:", res)