import cv2, numpy as np, os, glob

def detect_chars(img_path, out_prefix):
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (2,2)), iterations=1)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_RECT, (7,7)), iterations=2)
    dil = cv2.dilate(bw, cv2.getStructuringElement(cv2.MORPH_RECT, (3,3)), iterations=1)
    contours, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    H, W = gray.shape
    raw = [cv2.boundingRect(c) for c in contours]
    areas = [w*h for x,y,w,h in raw if w>=10 and h>=10]
    med = np.median(areas) if areas else 0

    boxes = []
    for x,y,w,h in raw:
        if w < 10 or h < 10: continue
        if w > W*0.15 or h > H*0.15: continue
        if med > 0 and w*h < med*0.35: continue
        boxes.append((x,y,x+w,y+h))

    boxes.sort(key=lambda b: (b[1]//20, b[0]))
    vis = img.copy()
    for i,(x1,y1,x2,y2) in enumerate(boxes):
        cv2.rectangle(vis,(x1,y1),(x2,y2),(0,0,255),2)
        cv2.putText(vis,str(i),(x1,max(y1-3,10)),cv2.FONT_HERSHEY_SIMPLEX,0.4,(0,0,255),1)
    cv2.imwrite(out_prefix+'_detected.jpg', vis)
    with open(out_prefix+'_det_boxes.txt','w') as f:
        for b in boxes: f.write(f'{b[0]} {b[1]} {b[2]} {b[3]}\n')
    print(img_path, 'boxes:', len(boxes))

if __name__ == '__main__':
    d = '/data/user23300128/shijue/data/pages'
    for p in ['val_page.png','test_page.png']:
        detect_chars(os.path.join(d,p), os.path.join(d, os.path.splitext(p)[0]))