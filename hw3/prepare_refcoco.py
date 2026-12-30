import os, json, re
from collections import defaultdict
from datasets import load_dataset

DATA_DIR = '/data/user23300128/CVDL3/data'
IMG_DIR = os.path.join(DATA_DIR, 'images')
ANN_DIR = os.path.join(DATA_DIR, 'annots')
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(ANN_DIR, exist_ok=True)

ds = load_dataset("lmms-lab/RefCOCO", split="val")
print("total val:", len(ds))

groups = defaultdict(list)
for item in ds:
    fn = item['file_name']
    m = re.search(r'(\d{12})', fn)
    img_id = m.group(1) if m else fn
    groups[img_id].append(item)

print("unique images:", len(groups))

selected = []
for img_id, items in groups.items():
    if len(items) < 3:
        continue
    # 只保留有 answer 的
    items = [it for it in items if it['answer']]
    if len(items) < 3:
        continue
    selected.append((img_id, items))
    if len(selected) >= 20:
        break

print("selected images:", len(selected))

for idx, (img_id, items) in enumerate(selected):
    img = items[0]['image']
    img_name = f"{idx:02d}.jpg"
    img.save(os.path.join(IMG_DIR, img_name))

    objects = []
    refs = []
    used_targets = set()
    for j, it in enumerate(items):
        bbox = [float(x) for x in it['bbox']]  # xywh -> 转 xyxy 可选
        x, y, w, h = bbox
        objects.append({
            "id": j,
            "bbox_xywh": [x, y, w, h],
            "bbox_xyxy": [x, y, x + w, y + h],
        })
        if len(refs) < 2 and j not in used_targets:
            refs.append({
                "text": it['answer'][0],
                "target_id": j
            })
            used_targets.add(j)

    ann = {"image": img_name, "objects": objects, "refs": refs}
    with open(os.path.join(ANN_DIR, f"{idx:02d}.json"), "w") as f:
        json.dump(ann, f, ensure_ascii=False, indent=2)

print("exported 20 images + annots")