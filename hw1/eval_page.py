import cv2, numpy as np, torch, os
import torch.nn.functional as F
from models import ResCNN

PAGE_DIR = '/data/user23300128/shijue/data/pages'
MODEL_PATH = '/data/user23300128/shijue/outputs/res_best.pt'
device = torch.device('cuda')

# 500类字表必须和训练时一致
common = "的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就分对成会可主发年动同工也能下过子说产种面而方后多定行学法所民得经十三之进着等部度家电力里如水化高自二理起小物现实加量都两体制机当使点从业本去把性好应开它合还因由其些然前外天政四日那社义事平形相全表间样与关各重新线内数正心反你明看原又么利比或但质气第向道命此变条只没结解问意建月公无系军很情者最立代想已通并提直题党程展五果料象员革位入常文总次品式活设及管特件长求老头基资边流路级少图山统接知较将组见计别她手角期根论运农指几九区强放决西被干做必战先回则任取据处队南给色光门即保治北造百规热领七海口东导器压志世金增争济阶油思术极交受联什认六共权收证改清己美再采转更单风切打白教速花带安场身车例真务具万每目至达走积示议声报斗完类八离华名确才科张信马节话米整空元况今集温传土许步群广石记需段研界拉林律叫且究观越织装影算低持音众书布复容儿须际商非验连断深难近矿千周委素技备半办青省列习响约支般史感劳便团往酸历市克何除消构府称太准精值号率族维划选标写存候毛亲快效斯院查江型眼王按格养易置派层片始却专状育厂京识适属圆包火住调满县局照参红细引听该铁价严龙飞"
chars = sorted(set(common))
char2idx = {c:i for i,c in enumerate(chars)}
idx2char = {i:c for c,i in char2idx.items()}

model = ResCNN(len(chars)).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

def preprocess(crop):
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim==3 else crop
    g = 255 - g
    g = cv2.resize(g, (64,64))
    t = torch.from_numpy(g).float().unsqueeze(0).unsqueeze(0) / 255.0
    return t

def run_page(img_path, box_path, out_prefix):
    img = cv2.imread(img_path)
    boxes = []
    with open(box_path) as f:
        for line in f:
            x1,y1,x2,y2 = map(int, line.split())
            boxes.append((x1,y1,x2,y2))

    preds = []
    vis = img.copy()
    for i,(x1,y1,x2,y2) in enumerate(boxes):
        crop = img[y1:y2, x1:x2]
        x = preprocess(crop).to(device)
        with torch.no_grad():
            out = model(x)
            idx = out.argmax(1).item()
        ch = idx2char[idx]
        preds.append((x1,y1,x2,y2,ch))
        cv2.rectangle(vis,(x1,y1),(x2,y2),(0,0,255),2)
        cv2.putText(vis, ch, (x1, max(y1-4,14)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,0,0), 2)

    cv2.imwrite(out_prefix+'_pred.jpg', vis)
    with open(out_prefix+'_pred.txt','w', encoding='utf-8') as f:
        for x1,y1,x2,y2,ch in preds:
            f.write(f'{x1} {y1} {x2} {y2} {ch}\n')
    print(img_path, 'done', len(preds))

if __name__ == '__main__':
    run_page(f'{PAGE_DIR}/val_page.png', f'{PAGE_DIR}/val_page_det_boxes.txt', f'{PAGE_DIR}/val_page')
    run_page(f'{PAGE_DIR}/test_page.png', f'{PAGE_DIR}/test_page_det_boxes.txt', f'{PAGE_DIR}/test_page')