import cv2, numpy as np, torch, os
from models import ResCNN

PAGE_DIR = '/data/user23300128/shijue/data/pages'
MODEL_PATH = '/data/user23300128/shijue/outputs/res_best.pt'
device = torch.device('cuda')

common = "的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就分对成会可主发年动同工也能下过子说产种面而方后多定行学法所民得经十三之进着等部度家电力里如水化高自二理起小物现实加量都两体制机当使点从业本去把性好应开它合还因由其些然前外天政四日那社义事平形相全表间样与关各重新线内数正心反你明看原又么利比或但质气第向道命此变条只没结解问意建月公无系军很情者最立代想已通并提直题党程展五果料象员革位入常文总次品式活设及管特件长求老头基资边流路级少图山统接知较将组见计别她手角期根论运农指几九区强放决西被干做必战先回则任取据处队南给色光门即保治北造百规热领七海口东导器压志世金增争济阶油思术极交受联什认六共权收证改清己美再采转更单风切打白教速花带安场身车例真务具万每目至达走积示议声报斗完类八离华名确才科张信马节话米整空元况今集温传土许步群广石记需段研界拉林律叫且究观越织装影算低持音众书布复容儿须际商非验连断深难近矿千周委素技备半办青省列习响约支般史感劳便团往酸历市克何除消构府称太准精值号率族维划选标写存候毛亲快效斯院查江型眼王按格养易置派层片始却专状育厂京识适属圆包火住调满县局照参红细引听该铁价严龙飞"
chars = sorted(set(common))
char2idx = {c:i for i,c in enumerate(chars)}
idx2char = {i:c for c,i in char2idx.items()}

model = ResCNN(len(chars)).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

def iou(a, b):
    ax1,ay1,ax2,ay2 = a; bx1,by1,bx2,by2 = b
    ix1,iy1 = max(ax1,bx1), max(ay1,by1)
    ix2,iy2 = min(ax2,bx2), min(ay2,by2)
    iw,ih = max(0,ix2-ix1), max(0,iy2-iy1)
    inter = iw*ih
    ua = (ax2-ax1)*(ay2-ay1)+(bx2-bx1)*(by2-by1)-inter
    return inter/ua if ua>0 else 0

def load_boxes(path, need_label=True):
    boxes=[]; labs=[]
    with open(path, encoding='utf-8') as f:
        for line in f:
            p=line.strip().split()
            if len(p) >= 4:
                boxes.append(tuple(map(int,p[:4])))
                labs.append(p[4] if len(p) >= 5 else '')
    return boxes, labs

def preprocess(crop):
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim==3 else crop
    g = 255 - g
    g = cv2.resize(g, (64,64))
    return torch.from_numpy(g).float().unsqueeze(0).unsqueeze(0)/255.0

img = cv2.imread(os.path.join(PAGE_DIR,'val_page.png'))
det_boxes, _ = load_boxes(os.path.join(PAGE_DIR,'val_page_det_boxes.txt'))
gt_boxes, gt_labels = load_boxes(os.path.join(PAGE_DIR,'val_page_gt.txt'))

# detection P/R
matched_det = set()
tp = 0
for gb in gt_boxes:
    best_i = -1; best_iou = 0
    for j, db in enumerate(det_boxes):
        v = iou(gb, db)
        if v > best_iou:
            best_iou = v; best_i = j
    if best_iou >= 0.5 and best_i not in matched_det:
        matched_det.add(best_i); tp += 1

precision = tp / len(det_boxes) if det_boxes else 0
recall = tp / len(gt_boxes) if gt_boxes else 0
print(f'Detection: P={precision:.4f} R={recall:.4f} TP={tp} det={len(det_boxes)} gt={len(gt_boxes)}')

# recognition Top-1 on gt boxes
correct=0; total=0
for (x1,y1,x2,y2), lab in zip(gt_boxes, gt_labels):
    crop = img[y1:y2, x1:x2]
    if crop.size == 0: continue
    x = preprocess(crop).to(device)
    with torch.no_grad():
        pred = idx2char[model(x).argmax(1).item()]
    total += 1
    if pred == lab: correct += 1
print(f'Recognition Top-1 on gt: {correct}/{total} = {correct/total:.4f}')
